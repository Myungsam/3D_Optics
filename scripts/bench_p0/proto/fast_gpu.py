"""FastRays prototype: branching f32 WGSL ray tracer, its surface table and its CPU f64 reference (plan 172-176, E5).

f32 results are for display and preview only (spec L62-63). The path signatures that drive physics always come from
CPU f64; the tracer's own signature exists only to measure agreement (AC-26).

Build a scene
    ``TableBuilder`` collects parts in bench millimetres and ``build()`` returns a ``FastTable``::

        b = TableBuilder()
        b.splitter("BS1", (0, 0, 0), (1, -1, 0), 15.0, r=0.5)
        b.mirror("M_A", (100, 0, 0), (-1, 1, 0), 15.0)
        b.lens_ideal("COL", (-50, 0, 0), (1, 0, 0), 19.0, f_mm=100.0)
        b.zmx("L1", "LA1131.zmx", (250, 80, 0), (0, 1, 0), wl_um=0.6328)   # SURF 1 vertex; +z of the ZMX in the bench
        b.plate("P", (0, 0, 50), (0, 0, 1), 12.7, thickness_mm=5.0, glass_name="N-BK7", wl_um=0.53)
        b.detector("D1", (150, 100, 0), (-1, 0, 0), half_width_mm=6.0)
        table = b.build()

    ``table_from_scene(scene)`` does the same from a resolved ``tests.data.bench_scenes.Scene`` (``resolve_scene`` fills
    its lens-dependent positions). ``demo_scene()`` is a ready scene with 10 parts and 2 splitters, four ZMX kinds
    included, for the view lane. ``source_rays(source, n)`` and ``fan_rays(...)`` give f64 rays.

    Rules kept in the table (plan 158-166): a surface exists only inside its ``extent``. A ZMX surface is the explicit
    aperture boundary, else the non-auto semi-diameter, else that of its glass section, else 3 w (``pilot_w_mm``); auto
    DIAM is never used. The image surface, COORDBRK and air-air surfaces with no aperture are left out. An air-air
    surface with an aperture blocks outside it, up to the part's largest extent. Media are stored per local side, from
    the sequential chief direction. Each glass gap has its own section id (0 = air).

Trace on the GPU
    ``device = acquire_device()`` gives a headless device; the view lane passes its pygfx device instead (it must not be
    created twice, and pygfx wants ``preconfigure_default_device`` first, plan 174). ``FastTracer`` owns the buffers::

        tracer = FastTracer(device, max_rays=1_000_000, max_segments=200_000, max_depth=16)
        tracer.set_table(table)                  # on a drag: keep arrays = table.arrays(), then move_part + set_table
        tracer.set_rays(pos, dir, n_display=20_000)
        encoder = device.create_command_encoder()
        tracer.encode(encoder)                   # compute passes only; no readback, no wait
        ...render pass with the same encoder...
        device.queue.submit([encoder.finish()])

    ``encode`` records ``1 + 2 * max_depth`` dispatches: empty the line buffer, then per generation one indirect trace
    dispatch and one ``prepare`` dispatch that turns the atomic append count into the next indirect arguments, so no CPU
    is involved after ``submit``. An empty generation costs a zero-size dispatch. Per generation a ray tests every
    surface (bounding sphere first), runs at most ``newton_limit`` sag evaluations per root, then appends 0, 1 or 2
    children.

    **Line buffer for the view:** ``tracer.segment_buffer`` (or your own buffer through ``segment_buffer=``; usage
    must include ``STORAGE``, and ``COPY_SRC`` for ``read_segments``) holds tightly packed ``f32`` x, y, z. A segment
    takes ``segment_stride`` vertices: with 3 (default) it is ``A, B, NaN``, for ``gfx.Line`` + ``LineMaterial``; with
    2 it is ``A, B``, for a segment material. Unused cells stay NaN, written as bits by ``control.wgsl``, so a smaller
    frame needs no count. pygfx binds ``format="3xf4"`` positions as ``array<f32>`` read at ``i * 3``, which is exactly
    this layout. Tested recipe (``test_pygfx_draws_the_line_buffer``), and the view layer's one private API spot::

        device = gfx.renderers.wgpu.get_shared().device     # after WgpuRenderer(canvas)
        tracer = FastTracer(device, ...)
        buf = gfx.Buffer(nbytes=tracer.segment_bytes, nitems=tracer.segment_vertices, format="3xf4")
        buf._wgpu_object = tracer.segment_buffer
        buf._wgpu_usage = int(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC)
        line = gfx.Line(gfx.Geometry(positions=buf), gfx.LineMaterial(thickness=1.0))

    The buffer has no CPU copy, so ``line`` has no bounding box: place the camera yourself.

    Only roots with ``id < n_display`` write segments, and all their descendants do too: 200k traced and 20k drawn is
    ``set_rays(pos, dir, n_display=20_000)``. Capacity: ``max_segments`` is a hard limit; further segments are counted
    in ``seg_count`` and dropped, so an undersized buffer loses the **last generations** and the picture stops
    mid-path. ``demo_scene`` needs 18 segments per displayed root. ``max_rays`` is the limit per generation, overflow
    is counted in ``ray_overflow``. Size them from the worst case: k splitters in series can reach ``n * 2**k`` rays
    per generation, and the ``min_power`` (1e-6) and ``max_depth`` limits stop what would otherwise never end.

    The ``read_*`` methods are for tests and scripts: they block and copy. The render loop never calls them.
    ``read_counters`` reports every counter of ``COUNTER_NAMES``; ``rays_traced`` adds the roots. ``max_generation`` and
    ``seg_count`` are the worst-branching numbers E4 asks for.

Limits (default device, no extra limits asked): 8 storage buffers per stage (the trace pipeline binds 7) and 128 MiB per
binding, so ``max_rays`` up to about 2.7 M with a 48-byte ray. ``acquire_device`` asks for the adapter's maximum.

Timing: **``queue.on_submitted_work_done_sync/async`` is broken in the pinned wgpu 0.32.0** (plan 408 names it). The
call raises ``TypeError``: ``_api.py:4083`` declares the callback with three arguments, ``webgpu.h:1468`` has four.
Until a newer wgpu fixes that, end a GPU clock with a fence: ``tracer.wait()`` copies and maps 4 bytes, a blocking
readback that belongs only in a measurement, or use the adapter's ``timestamp-query`` feature (the Arc 140V has it).

Compare with f64
    ``cpu_trace(table, pos, dir, ...)`` is the same algorithm in numpy f64, using ``optray``'s sag functions, Newton
    tolerance and Snell code (the same ``max_depth``, ``min_power`` and ``escape_len``). Use the same f64 rays: the
    tracer rounds them to f32 on upload. ``compare_events(gpu_events, cpu_result, wl_um)`` matches events by
    (root id, signature) and returns the errors AC-26 needs. ``SagProbe`` evaluates the WGSL sag and intersection
    directly. E5 (``e5_sag.py``) is the worked example.

GPU f64 (E9)
    Every shader goes through ``alias real = f32;`` in ``types.wgsl``, and ``load_wgsl(..., real="f64")`` swaps that one
    word. ``FastTracer(device, real="f64")`` and ``SagProbe(device, table, real="f64")`` then use 8-byte reals and f64
    tolerances (``T_EPS`` 1e-7, Newton tolerance 1e-12): the numpy dtypes follow ``real`` through the WGSL layout rules.
    The device must have ``shader-f64``; check the adapter first (``adapter.features``). The line buffer stays f32. A
    lane that prefers its own ``*_f64.wgsl`` files passes their names to ``load_wgsl`` through ``sources=``.

Numerics, for whoever ports this to ``rays/fast/``
    - No reliance on NaN or infinity anywhere in WGSL: naga removed ``isNan`` (pygfx ``line.wgsl`` says so) and a
      compiler may assume neither exists. Domain checks are comparisons, and failure travels in ``ok`` flags.
    - No error-free transforms (TwoSum, Dekker): nothing in WGSL promises a driver will not reassociate them away.
      This is not theoretical: the Intel Vulkan driver turned ``(p - hi) - lo`` into ``p - (hi + lo)`` (``to_local`` has
      the story and the form that survives, E5's control ``origin_lo`` watches it). NVIDIA and AMD are unverified.
    - ``T_EPS`` is 2e-4 mm for f32 (the f64 plan value 1e-7 mm is below one ulp at 1 mm): at 500 mm one ulp is 3e-5 mm.
      On the surface a ray just left, the root nearest the start is dropped, so a grazing exit does not self-hit.
    - There is no bracket search: a chord crossing an asphere twice from one seed finds one root (plan 168 has it for
      ``PreciseRays``). The two zero-thickness cases of plan 164 are approximated by accepting ``t > -T_EPS`` on other
      surfaces; the "next in part order" tie-break is not implemented.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import common
import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import INTERSECT_MAX_ITER, INTERSECT_TOL_MM
from optray.contracts.zmx_types import (
    PARAXIAL_FOCAL_PARM,
    Aperture,
    Surface,
    build_system,
    make_surface,
)
from optray.geometry.apertures import aperture_pass
from optray.geometry.frames import surface_frames
from optray.optics.paraxial_element import deflect
from optray.trace.tracer import ROUNDOFF_FLOOR_ULPS, _normals, _reflect, _refract
from optray.zmx.load import load_zmx

if TYPE_CHECKING:
    import wgpu

F64 = NDArray[np.float64]

SHADER_DIR = Path(__file__).resolve().parents[1] / "shaders"

KIND_PLANE, KIND_STANDARD, KIND_EVENASPH, KIND_ODDASPHE, KIND_TOROIDAL = range(5)
KIND_CODE = {
    "STANDARD": KIND_STANDARD,
    "EVENASPH": KIND_EVENASPH,
    "ODDASPHE": KIND_ODDASPHE,
    "TOROIDAL": KIND_TOROIDAL,
    "PARAXIAL": KIND_PLANE,
}
INT_REFRACT, INT_MIRROR, INT_SPLIT, INT_PARAXIAL, INT_ABSORB = range(5)
EXT_CIRC, EXT_RECT = 0, 1
AP_NONE, AP_CIRC, AP_RECT, AP_ELLIP = range(4)
AP_CODE = {"circ": AP_CIRC, "rect": AP_RECT, "ellip": AP_ELLIP}

NO_SURFACE = 0xFFFF
V_THROUGH, V_REFLECT, V_ABSORB, V_STOPPED = range(4)
CODE_ESCAPE = 0xFFFFFFFC
CODE_RIM_NONE = 0xFFFFFFFF
SIG_INIT = 2166136261
SIG_PRIME = 16777619

COUNTER_NAMES = (
    "out_count",
    "seg_count",
    "event_count",
    "total_rays",
    "max_generation",
    "escaped",
    "absorbed",
    "vignetted",
    "rim_absorbed",
    "medium_mismatch",
    "depth_limited",
    "low_power",
    "tir",
    "ray_overflow",
    "newton_failed",
    "max_newton",
)

T_EPS_F32 = 2e-4
"""mm. Far above the f32 hit round-off at 500 mm (one ulp is 3e-5 mm), far below any real gap."""
T_EPS_F64 = 1e-7
"""mm. Plan 164."""
NEWTON_TOL_F32 = 1e-5
"""mm. Newton step tolerance in f32, about 3 ulp at 50 mm; the round-off floor takes over above that."""
NEWTON_LIMIT = 8
"""Sag evaluations per root, plan 409."""
ESCAPE_MM = 1000.0
"""A ray leaving the scene in air is drawn this far; its end point is not a physical hit."""
MIN_POWER = 1e-6
"""Plan 165."""
MAX_DEPTH = 32
"""Plan 165."""
AIR = 0
REFERENCE_PLACEMENTS = {
    "origin": ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "xyz +500": ((499.93, 499.87, 499.81), (0.0, 0.0, 1.0)),
    "xyz -500": ((-499.93, -499.87, -499.81), (0.0, 0.0, 1.0)),
    "+500 tilted": ((499.93, -499.87, 499.81), (1.0, 2.0, 3.0)),
    "-500 tilted": ((-499.93, 499.87, -499.81), (-2.0, 1.0, 2.0)),
}
"""Where ``gpu_reference.npz`` places the lens table: part position and axis, mm. A round position such as 500.0
would be exactly representable in f32 and hide the rounding of the origin that ±500 mm is there to test."""

RIM_ULPS = 4.0
"""Allowance on 1 - (1 + k) c² r², in ulps of 1: a point on a hemisphere's rim stays inside the sag domain."""

_EPS_F32 = float(np.finfo(np.float32).eps)
_EPS_F64 = float(np.finfo(np.float64).eps)
_F32_PAD_REL = 1e-5
_F32_PAD_ABS = 2e-3


def _real_type(real: str) -> type[np.floating[Any]]:
    if real not in ("f32", "f64"):
        raise ValueError(f"real must be f32 or f64, got {real!r}")
    return np.float32 if real == "f32" else np.float64


def _tolerances(real: str) -> dict[str, float]:
    if real == "f32":
        return {"t_eps": T_EPS_F32, "tol": NEWTON_TOL_F32, "ulps_eps": ROUNDOFF_FLOOR_ULPS * _EPS_F32}
    return {"t_eps": T_EPS_F64, "tol": INTERSECT_TOL_MM, "ulps_eps": ROUNDOFF_FLOOR_ULPS * _EPS_F64}


# ---- surface table ------------------------------------------------------------


def _unit(v: Sequence[float]) -> F64:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def frame_from_normal(normal: Sequence[float], x_axis: Sequence[float] | None = None) -> F64:
    """Local -> global rotation (columns x, y, z), local z = ``normal``; x from ``x_axis`` or the least aligned axis."""
    z = _unit(normal)
    if x_axis is None:
        x_axis = np.eye(3)[int(np.argmin(np.abs(z)))]
    x = np.asarray(x_axis, dtype=np.float64)
    x = _unit(x - np.dot(x, z) * z)
    return np.column_stack([x, np.cross(z, x), z])


@dataclass(frozen=True)
class TableSurface:
    """One surface in the bench, in f64: the CPU's truth, of which the GPU row is a rounding."""

    label: str
    surface: Surface  # shape only: kind, curv, conic, parm
    rotation: F64  # local -> global, columns are the local axes
    origin: F64
    interaction: int
    n_minus: float
    n_plus: float
    sec_minus: int
    sec_plus: int
    extent: tuple[int, float, float, float, float]  # kind, a, b, centre x, centre y
    aperture: Aperture | None = None  # blocks inside the extent; None when the extent is the aperture
    split_r: float = 0.0
    part: int = 0


@dataclass
class FastTable:
    """The surface table of one scene: ``rows`` plus the arrays the GPU row is packed from."""

    rows: list[TableSurface]
    bound: F64  # (M, 4) surface bounding sphere, global: centre, radius
    part_bound: F64  # (M, 4) part bounding sphere, global: centre, radius

    def index(self, label: str) -> int:
        """Row index of the surface called ``label``."""
        return next(i for i, row in enumerate(self.rows) if row.label == label)

    def arrays(self) -> dict[str, NDArray[Any]]:
        """Numeric form of the table: all a GPU run needs, and what ``gpu_reference.npz`` stores."""
        m = len(self.rows)
        out: dict[str, NDArray[Any]] = {
            "rot": np.zeros((m, 3, 3)),
            "origin": np.zeros((m, 3)),
            "bound": self.bound.copy(),
            "part_bound": self.part_bound.copy(),
            "shape": np.zeros((m, 4)),
            "quad": np.zeros((m, 4)),
            "coef": np.zeros((m, 8)),
            "extent": np.zeros((m, 4)),
            "aperture": np.zeros((m, 4)),
            "aperture2": np.zeros((m, 4)),
            "optics": np.zeros((m, 4)),
            "ids": np.zeros((m, 8), dtype=np.uint32),
        }
        for i, row in enumerate(self.rows):
            shape, quad, coef, kind = shape_terms(row.surface)
            out["rot"][i] = row.rotation.T  # rows of global -> local
            out["origin"][i] = row.origin
            out["shape"][i] = shape
            out["quad"][i] = quad
            out["coef"][i] = coef
            ext_kind, a, b, cx, cy = row.extent
            out["extent"][i] = (a, b, cx, cy)
            ap_kind, obsc = AP_NONE, 0
            if row.aperture is not None:
                ap = row.aperture
                ap_kind, obsc = AP_CODE[ap.kind], int(ap.obscuration)
                out["aperture"][i] = (ap.a, ap.b, ap.dx, ap.dy)
                out["aperture2"][i, 0] = ap.r_min
            inv_f = 0.0
            if row.interaction == INT_PARAXIAL:
                inv_f = 1.0 / dict(row.surface.parm)[PARAXIAL_FOCAL_PARM]
            out["optics"][i] = (row.n_minus, row.n_plus, row.split_r, inv_f)
            out["ids"][i] = (kind, row.interaction, row.sec_minus, row.sec_plus, ext_kind, ap_kind, obsc, row.part)
        return out


def shape_terms(surface: Surface) -> tuple[F64, F64, F64, int]:
    """The GPU's view of a shape: (c, (1+k)c², R, 0), base quadric (cx, cy, cz, exact), polynomial terms, kind code."""
    if surface.kind == "PARAXIAL" or (surface.kind == "STANDARD" and surface.curv == 0.0):
        return np.zeros(4), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(8), KIND_PLANE
    c, k = surface.curv, surface.conic
    parm = surface.parm_dense(8)
    coef = np.zeros(8)
    big_r = 0.0
    if surface.kind == "TOROIDAL":
        big_r = parm[0]
        coef[:7] = parm[1:]
    elif surface.kind in ("EVENASPH", "ODDASPHE"):
        coef[:] = parm
    exact = 1.0 if surface.kind == "STANDARD" or not any(parm) else 0.0
    cx = 0.0 if surface.kind == "TOROIDAL" and big_r == 0.0 else (1.0 / big_r if surface.kind == "TOROIDAL" else c)
    quad = np.array([cx, c, c * (1.0 + k), exact])
    shape = np.array([c, (1.0 + k) * c * c, big_r, 0.0])
    return shape, quad, coef, KIND_CODE[surface.kind]


def _sphere_of(row: TableSurface) -> tuple[F64, float]:
    """Bounding sphere of a surface inside its extent, global."""
    ext_kind, a, b, cx, cy = row.extent
    grid = np.linspace(-1.0, 1.0, 65)
    gx, gy = np.meshgrid(cx + a * grid, cy + b * grid)
    if ext_kind == EXT_CIRC:
        keep = (gx - cx) ** 2 + (gy - cy) ** 2 <= a * a * (1.0 + 1e-9)
        gx, gy = gx[keep], gy[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = _sag(row.surface, gx.ravel(), gy.ravel())[0]
    z = np.asarray(z, dtype=np.float64)
    z = z[np.isfinite(z)]
    zmin, zmax = (float(z.min()), float(z.max())) if z.size else (0.0, 0.0)
    half_diag = math.hypot(a, b) if ext_kind == EXT_RECT else a
    radius = math.hypot(half_diag, 0.5 * (zmax - zmin))
    centre_local = np.array([cx, cy, 0.5 * (zmin + zmax)])
    return row.origin + row.rotation @ centre_local, radius * (1.0 + 1e-9) + 1e-6


class TableBuilder:
    """Collects parts in bench mm and builds a ``FastTable``; see the module docstring."""

    def __init__(self, glass: GlassProvider | None = None) -> None:
        self._glass = glass
        self._rows: list[TableSurface] = []
        self._part = 0
        self._section = 0

    @property
    def glass(self) -> GlassProvider:
        if self._glass is None:
            from optray.glass.catalog import default_glass_provider

            self._glass = default_glass_provider()
        return self._glass

    def _next_part(self) -> int:
        self._part += 1
        return self._part - 1

    def _next_section(self) -> int:
        self._section += 1
        if self._section > 0xFF:
            raise ValueError("more than 255 glass sections: the ray tag holds 8 bits")
        return self._section

    def _plane(self, label: str, position: Sequence[float], rotation: F64, radius: float, **fields: Any) -> None:
        fields.setdefault("surface", make_surface(0, "STANDARD"))
        fields.setdefault("n_minus", 1.0)
        fields.setdefault("n_plus", 1.0)
        fields.setdefault("sec_minus", AIR)
        fields.setdefault("sec_plus", AIR)
        fields.setdefault("extent", (EXT_CIRC, radius, radius, 0.0, 0.0))
        self._rows.append(TableSurface(label, rotation=rotation, origin=np.asarray(position, float), **fields))

    def mirror(self, label: str, position: Sequence[float], normal: Sequence[float], radius: float) -> None:
        """A flat mirror disc; it reflects from both sides."""
        rotation = frame_from_normal(normal)
        self._plane(label, position, rotation, radius, interaction=INT_MIRROR, part=self._next_part())

    def splitter(
        self, label: str, position: Sequence[float], normal: Sequence[float], radius: float, r: float = 0.5
    ) -> None:
        """A flat beam splitter disc with power reflectance ``r``, no thickness, air on both sides."""
        rotation = frame_from_normal(normal)
        self._plane(label, position, rotation, radius, interaction=INT_SPLIT, split_r=r, part=self._next_part())

    def lens_ideal(
        self, label: str, position: Sequence[float], axis: Sequence[float], radius: float, f_mm: float
    ) -> None:
        """An ideal thin lens (PARAXIAL): f > 0 converges in either direction."""
        surface = make_surface(0, "PARAXIAL", parm=((PARAXIAL_FOCAL_PARM, f_mm),))
        self._plane(
            label,
            position,
            frame_from_normal(axis),
            radius,
            surface=surface,
            interaction=INT_PARAXIAL,
            part=self._next_part(),
        )

    def detector(
        self,
        label: str,
        position: Sequence[float],
        normal: Sequence[float],
        half_width_mm: float,
        u_axis: Sequence[float] | None = None,
    ) -> None:
        """A square absorbing plane of half width ``half_width_mm``; rays outside it pass by."""
        rotation = frame_from_normal(normal, u_axis)
        extent = (EXT_RECT, half_width_mm, half_width_mm, 0.0, 0.0)
        self._plane(
            label, position, rotation, half_width_mm, extent=extent, interaction=INT_ABSORB, part=self._next_part()
        )

    def plate(
        self,
        label: str,
        position: Sequence[float],
        normal: Sequence[float],
        radius: float,
        *,
        thickness_mm: float,
        glass_name: str,
        wl_um: float,
    ) -> None:
        """A parallel plate; ``position`` is the first face along ``normal``."""
        system = build_system([make_surface(0), make_surface(1, glass_name=glass_name), make_surface(2)])
        n = self.glass.indices(system, wl_um)[1]
        rotation = frame_from_normal(normal)
        part, section = self._next_part(), self._next_section()
        common_fields = {"interaction": INT_REFRACT, "part": part}
        self._plane(f"{label}:1", position, rotation, radius, n_plus=n, sec_plus=section, **common_fields)
        back = np.asarray(position, float) + thickness_mm * rotation[:, 2]
        self._plane(f"{label}:2", back, rotation, radius, n_minus=n, sec_minus=section, **common_fields)

    def zmx(
        self,
        label: str,
        file_name: str,
        position: Sequence[float],
        axis: Sequence[float],
        *,
        wl_um: float,
        x_axis: Sequence[float] | None = None,
        pilot_w_mm: float | None = None,
    ) -> None:
        """A ZMX file as one part: ``position`` = SURF 1 vertex, ``axis`` = the file's +z in the bench."""
        result = load_zmx(common.zmx_path(file_name), glass=self.glass)
        if not result.ok or result.system is None:
            raise ValueError(f"{file_name}: {result.message}")
        system = result.system
        pose = frame_from_normal(axis, x_axis)
        media = self.glass.indices(system, wl_um)
        frames = surface_frames(system)
        surfaces = system.surfaces
        last = len(surfaces) - 1
        sections = [AIR] * len(surfaces)
        for k in range(1, last):
            s = surfaces[k]
            if media[k] == 1.0:
                sections[k] = AIR
            elif s.kind == "COORDBRK" or s.is_mirror:
                sections[k] = sections[k - 1]
            else:
                sections[k] = self._next_section()
        part = self._next_part()
        kept: list[tuple[int, dict[str, Any]]] = []
        way = 1.0
        for k in range(1, last):
            s = surfaces[k]
            if s.kind == "COORDBRK":
                continue
            before, after = media[k - 1], media[k]
            sec_before, sec_after = sections[k - 1], sections[k]
            if s.is_mirror:
                interaction = INT_MIRROR
                after, sec_after = before, sec_before
            elif before == 1.0 and after == 1.0 and not s.apertures:
                continue
            else:
                interaction = INT_REFRACT
            n_minus, n_plus = (before, after) if way > 0.0 else (after, before)
            sec_minus, sec_plus = (sec_before, sec_after) if way > 0.0 else (sec_after, sec_before)
            kept.append(
                (
                    k,
                    {
                        "interaction": interaction,
                        "n_minus": n_minus,
                        "n_plus": n_plus,
                        "sec_minus": sec_minus,
                        "sec_plus": sec_plus,
                    },
                )
            )
            if s.is_mirror:
                way = -way
        extents = {k: _zmx_extent(system, k, sections, pilot_w_mm) for k, _ in kept}
        widest = max((max(abs(e[1]), abs(e[2])) for e in extents.values() if e is not None), default=0.0)
        for k, fields in kept:
            s = surfaces[k]
            extent = extents[k]
            aperture = None
            blocking = bool(s.apertures) and media[k - 1] == 1.0 and media[k] == 1.0 and not s.is_mirror
            if blocking:
                aperture = s.apertures[0]
                extent = (EXT_CIRC, widest, widest, aperture.dx, aperture.dy)
            matrix = np.asarray(frames[k].matrix, dtype=np.float64)
            self._rows.append(
                TableSurface(
                    f"{label}:S{k}",
                    surface=s,
                    rotation=pose @ matrix[:3, :3],
                    origin=np.asarray(position, float) + pose @ matrix[:3, 3],
                    extent=extent,
                    aperture=aperture,
                    part=part,
                    **fields,
                )
            )

    def shape(
        self,
        label: str,
        surface: Surface,
        position: Sequence[float],
        normal: Sequence[float],
        extent: tuple[int, float, float, float, float],
        *,
        interaction: int = INT_REFRACT,
    ) -> None:
        """One bare surface of any shape, air on both sides: for probes, synthetic coverage and curved mirrors."""
        rotation = frame_from_normal(normal)
        self._plane(label, position, rotation, 0.0, surface=surface, extent=extent, interaction=interaction)
        self._rows[-1] = replace(self._rows[-1], part=self._next_part())

    def build(self) -> FastTable:
        spheres = [_sphere_of(row) for row in self._rows]
        bound = np.array([[*centre, radius] for centre, radius in spheres], dtype=np.float64).reshape(-1, 4)
        part_bound = np.zeros_like(bound)
        for part in {row.part for row in self._rows}:
            members = [i for i, row in enumerate(self._rows) if row.part == part]
            centre = bound[members, :3].mean(axis=0)
            radius = float(np.max(np.linalg.norm(bound[members, :3] - centre, axis=1) + bound[members, 3]))
            part_bound[members] = (*centre, radius)
        return FastTable(list(self._rows), bound, part_bound)


def _zmx_extent(
    system: Any, k: int, sections: list[int], pilot_w_mm: float | None
) -> tuple[int, float, float, float, float]:
    """Physical extent of ZMX surface ``k`` (plan 158): never an auto DIAM."""
    surfaces = system.surfaces

    def stated(s: Surface) -> tuple[int, float, float, float, float] | None:
        if s.apertures:
            ap = s.apertures[0]
            if ap.kind == "rect":
                return (EXT_RECT, ap.a, ap.b, ap.dx, ap.dy)
            radius = max(ap.a, ap.b) if ap.kind == "ellip" else ap.a
            return (EXT_CIRC, radius, radius, ap.dx, ap.dy)
        if not s.semi_diameter_auto and s.semi_diameter > 0.0:
            return (EXT_CIRC, s.semi_diameter, s.semi_diameter, 0.0, 0.0)
        return None

    own = stated(surfaces[k])
    if own is not None:
        return own
    # the same glass section: the surface on the other side of a glass gap
    for other in (k + 1, k - 1):
        gap = min(k, other)
        if 1 <= other < len(surfaces) - 1 and sections[gap] != AIR:
            found = stated(surfaces[other])
            if found is not None:
                return found
    if pilot_w_mm is None:
        raise ValueError(f"surface {k} of {system.name}: no stated extent, and no pilot_w_mm for the 3 w rule")
    return (EXT_CIRC, 3.0 * pilot_w_mm, 3.0 * pilot_w_mm, 0.0, 0.0)


def table_from_scene(
    scene: Any,
    *,
    wl_um: float | None = None,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    glass: GlassProvider | None = None,
) -> FastTable:
    """The table of a resolved ``bench_scenes.Scene``, moved by ``offset`` mm. Takes any object of that shape."""
    wl = scene.source.wl_um if wl_um is None else wl_um
    builder = TableBuilder(glass)
    shift = np.asarray(offset, dtype=np.float64)
    for part in scene.parts:
        if part.position is None:
            raise ValueError(f"part {part.id} has no position: call resolve_scene first")
        position = np.asarray(part.position, dtype=np.float64) + shift
        if part.kind == "mirror":
            builder.mirror(part.id, position, part.normal, part.radius_mm)
        elif part.kind == "splitter":
            builder.splitter(part.id, position, part.normal, part.radius_mm, r=part.params.get("R", 0.5))
        elif part.kind == "lens_ideal":
            builder.lens_ideal(part.id, position, part.normal, part.radius_mm, part.params["f_mm"])
        elif part.kind == "lens_zmx":
            builder.zmx(part.id, part.params["zmx"], position, part.normal, wl_um=wl)
        elif part.kind == "plate":
            builder.plate(
                part.id,
                position,
                part.normal,
                part.radius_mm,
                thickness_mm=part.params["thickness_mm"],
                glass_name=part.params["glass"],
                wl_um=wl,
            )
        else:
            raise ValueError(f"unknown part kind {part.kind!r}")
    for det in scene.detectors:
        builder.detector(det.id, np.asarray(det.position, float) + shift, det.normal, det.half_width_mm, det.u_axis)
    return builder.build()


def resolve_scene(scene: Any, glass: GlassProvider | None = None) -> Any:
    """``bench_scenes.resolve`` with the lens values computed from the ZMX at ``scene.rule.wl_um``."""
    if scene.rule is None:
        return scene
    from optray.glass.catalog import default_glass_provider
    from optray.paraxial.cardinal import cardinal_points
    from tests.data.bench_scenes import LensValues, resolve

    provider = glass if glass is not None else default_glass_provider()
    result = load_zmx(common.zmx_path(scene.rule.zmx), glass=provider)
    if not result.ok or result.system is None:
        raise ValueError(f"{scene.rule.zmx}: {result.message}")
    card = cardinal_points(result.system, scene.rule.wl_um, provider)
    surfaces = result.system.surfaces
    thickness = float(sum(surfaces[k].thickness for k in range(1, len(surfaces) - 2)))
    return resolve(scene, LensValues(efl_mm=card.efl_mm, bfl_mm=card.bfl_mm, thickness_mm=thickness))


def reference_scenes() -> list[tuple[str, Any, tuple[float, float, float]]]:
    """(label, resolved scene, bench offset) of the AC-26 comparison: §7 scenes, and copies moved out to ±500 mm."""
    from tests.data import bench_scenes as bs

    plain = [
        ("S-Mich-L a=1", bs.s_mich_l(1.0)),
        ("S-Mich-L a=0.1", bs.s_mich_l(0.1)),
        ("S-MZ-L a=1", bs.s_mz_l(1.0)),
        ("S-T a=1", bs.s_t(alpha_mrad=1.0)),
        ("S-S", bs.s_s(d_um=0.0)),
        ("S-S far", bs.s_s(d_um=0.0, far=True)),
        ("S-D L=10", bs.s_d(10.0)),
        ("S-L", bs.s_l()),
        ("S-L-AL", bs.s_l_al()),
        ("S-ML", bs.s_ml()),
        ("S-L-B", bs.s_l_b()),
        ("S-TS", bs.s_ts()),
        ("S-EV", bs.s_ev()),
        ("S-LI", bs.s_li()),
    ]
    moved = [
        ("S-ML @500", bs.s_ml(), (450.13, 400.27, -450.31)),
        ("S-MZ-L a=1 @500", bs.s_mz_l(1.0), (400.13, 400.27, 480.31)),
        ("S-L @500", bs.s_l(), (-500.13, -500.27, 500.31)),
        ("S-LI @500", bs.s_li(), (-480.13, 490.27, 480.31)),
    ]
    out = [(label, resolve_scene(scene), (0.0, 0.0, 0.0)) for label, scene in plain]
    out += [(label, resolve_scene(scene), offset) for label, scene, offset in moved]
    return out


def demo_scene(wl_um: float = 0.5876) -> FastTable:
    """10 parts, 2 splitters, every sag kind: the E4 and E5 timing scene. Rays from ``demo_rays``.

    A Mach-Zehnder folded along +x and +y: COL (ideal lens), BS1, M_A, M_B, BS2 and, in its arms, LA1131 (STANDARD) and
    AX2510-A (ODDASPHE); behind BS2 toward D1, AL100200G (EVENASPH) and 45-940 (TOROIDAL). The other exit of BS2 leaves
    the scene along +y. Spans x from -60 to 680 mm.
    """
    b = TableBuilder()
    leg = 200.0
    n = (1.0, -1.0, 0.0)
    b.lens_ideal("COL", (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, f_mm=1000.0)
    b.splitter("BS1", (0.0, 0.0, 0.0), n, 19.0, r=0.5)
    b.mirror("M_A", (leg, 0.0, 0.0), (-1.0, 1.0, 0.0), 19.0)
    b.mirror("M_B", (0.0, leg, 0.0), n, 19.0)
    b.splitter("BS2", (leg, leg, 0.0), n, 19.0, r=0.5)
    b.zmx("LA", "LA1131.zmx", (leg, 60.0, 0.0), (0.0, 1.0, 0.0), wl_um=wl_um)
    b.zmx("AX", "AX2510-A.zmx", (70.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.zmx("AL", "AL100200G.zmx", (leg + 40.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.zmx("TO", "45-940.zmx", (leg + 300.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.detector("D1", (leg + 480.0, leg, 0.0), (-1.0, 0.0, 0.0), 40.0)
    return b.build()


def demo_rays(n: int, seed: int = 0) -> tuple[F64, F64]:
    """Rays for ``demo_scene``: a beam of radius 6 mm, up to 2 mrad off axis, starting 100 mm before COL."""
    return fan_rays((-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), n, radius=6.0, theta=2e-3, back_mm=100.0, seed=seed)


# ---- rays ---------------------------------------------------------------------


def source_rays(source: Any, n: int, seed: int = 0) -> tuple[F64, F64]:
    """f64 rays of a ``bench_scenes.Source``: (N, 3) positions and unit directions.

    Laser: position Gaussian about the waist (1/e² radius w), slope Gaussian (1/e² half angle λ/πw). LED: position
    uniform on the emitter, slope Gaussian (1/e² half angle θ). Both truncated at 2.5 of the 1/e² value.
    """
    rng = np.random.default_rng(seed)
    z = _unit(source.direction)
    x = _unit(np.asarray(source.x_axis, float) - np.dot(source.x_axis, z) * z)
    y = np.cross(z, x)

    def gaussian(scale: float) -> F64:
        out = rng.normal(0.0, 0.5 * scale, n)
        bad = np.abs(out) > 2.5 * scale
        while bad.any():
            out[bad] = rng.normal(0.0, 0.5 * scale, int(bad.sum()))
            bad = np.abs(out) > 2.5 * scale
        return out

    if source.kind == "laser":
        px, py = gaussian(source.w_mm), gaussian(source.w_mm)
        theta = source.wl_um * 1e-3 / (math.pi * source.w_mm)
    else:
        width, height = source.emitter_mm if source.emitter_mm is not None else (0.0, 0.0)
        px = rng.uniform(-0.5 * width, 0.5 * width, n) if width > 0.0 else np.zeros(n)
        py = rng.uniform(-0.5 * height, 0.5 * height, n) if height > 0.0 else np.zeros(n)
        theta = source.theta_rad if source.theta_rad is not None else source.w_mm / 100.0
    sx, sy = gaussian(theta), gaussian(theta)
    pos = np.asarray(source.position, float) + px[:, None] * x + py[:, None] * y
    direction = z + sx[:, None] * x + sy[:, None] * y
    return pos, direction / np.linalg.norm(direction, axis=1, keepdims=True)


def fan_rays(
    centre: Sequence[float],
    axis: Sequence[float],
    n: int,
    *,
    radius: float,
    theta: float,
    back_mm: float,
    seed: int = 0,
) -> tuple[F64, F64]:
    """f64 rays through a disc of ``radius`` about ``centre``, from ``back_mm`` behind it, up to ``theta`` rad off."""
    rng = np.random.default_rng(seed)
    rotation = frame_from_normal(axis)
    r = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    tilt = theta * np.sqrt(rng.uniform(0.0, 1.0, n))
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    d_local = np.column_stack([np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), np.cos(tilt)])
    through = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)])
    p_local = through - back_mm * d_local
    return np.asarray(centre, float) + p_local @ rotation.T, d_local @ rotation.T


def surface_points(
    extent: tuple[int, float, float, float, float], n: int, *, stratum: str = "uniform", seed: int = 0
) -> F64:
    """(N, 2) local (x, y) inside an extent, rounded inward to f32.

    ``uniform``: uniform over the whole extent, what the plan's 100k points are. ``rim``: the outer 1 % of the radius,
    or of each half width of a rectangle in turn. ``vertex``: log-uniform in r from 1e-6 mm to min(1 mm, half the
    extent), the first point being the exact vertex. The last two stress a sliver the uniform sample barely visits.
    """
    if stratum not in ("uniform", "rim", "vertex"):
        raise ValueError(f"unknown stratum {stratum!r}")
    rng = np.random.default_rng(seed)
    ext_kind, a, b, cx, cy = extent
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    if stratum == "vertex":
        r = 10.0 ** rng.uniform(-6.0, math.log10(min(1.0, 0.5 * min(a, b))), n)
        points = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
        points[0] = 0.0
    elif ext_kind == EXT_RECT:
        points = np.column_stack([rng.uniform(-a, a, n), rng.uniform(-b, b, n)])
        if stratum == "rim":
            on_x = rng.uniform(size=n) < 0.5
            side = rng.choice((-1.0, 1.0), n)
            points[on_x, 0] = side[on_x] * a * rng.uniform(0.99, 1.0, int(on_x.sum()))
            points[~on_x, 1] = side[~on_x] * b * rng.uniform(0.99, 1.0, int((~on_x).sum()))
    else:
        r = a * (rng.uniform(0.99, 1.0, n) if stratum == "rim" else np.sqrt(rng.uniform(0.0, 1.0, n)))
        points = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    rounded = points.astype(np.float32)
    outward = np.abs(rounded.astype(np.float64)) > np.abs(points)
    rounded[outward] = np.nextafter(rounded[outward], np.float32(0.0))
    out = rounded.astype(np.float64)
    out[:, 0] += cx
    out[:, 1] += cy
    return out


def move_part(arrays: dict[str, NDArray[Any]], part: int, delta: Sequence[float]) -> None:
    """Move one part of a table's ``arrays()`` in place by ``delta`` mm: the cheap per-frame path of a drag."""
    pick = arrays["ids"][:, 7] == part
    arrays["origin"][pick] += delta
    arrays["bound"][pick, :3] += delta
    arrays["part_bound"][pick, :3] += delta


# ---- CPU f64 reference --------------------------------------------------------


@cache
def _sag_entry(kind: str) -> Any:
    module, attr = ENTRYPOINTS[f"sag.{kind}"].split(":")
    return getattr(importlib.import_module(module), attr)


def _sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """optray's own sag: (z, dz/dx, dz/dy)."""
    return _sag_entry(surface.kind)(surface, x, y)


def cpu_sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """(z, dz/dx, dz/dy) in f64 from ``src/optray/geometry/sag``: the reference of the WGSL sag."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z, gx, gy = _sag(surface, np.asarray(x, np.float64), np.asarray(y, np.float64))
    shape = np.broadcast_shapes(np.shape(z), np.shape(gx), np.shape(gy))
    return (np.broadcast_to(z, shape).copy(), np.broadcast_to(gx, shape).copy(), np.broadcast_to(gy, shape).copy())


def _cpu_quadric_seeds(quad: F64, q: F64, d: F64, t0: F64) -> tuple[F64, F64, NDArray[np.int8]]:
    """``quadric_seeds`` of intersect.wgsl: (t1, t2, how many)."""
    cx, cy, cz = quad[:3]
    a = cx * d[:, 0] ** 2 + cy * d[:, 1] ** 2 + cz * d[:, 2] ** 2
    b = cx * q[:, 0] * d[:, 0] + cy * q[:, 1] * d[:, 1] + cz * q[:, 2] * d[:, 2] - d[:, 2]
    c = cx * q[:, 0] ** 2 + cy * q[:, 1] ** 2 + cz * q[:, 2] ** 2 - 2.0 * q[:, 2]
    disc = b * b - a * c
    n = np.zeros(len(q), dtype=np.int8)
    t1, t2 = np.zeros(len(q)), np.zeros(len(q))
    real_root = disc >= 0.0
    root = np.sqrt(np.maximum(disc, 0.0))
    h = np.where(b >= 0.0, -(b + root), -(b - root))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ta = c / h
        tb = h / a
    zero = real_root & (h == 0.0)
    n[zero & (a != 0.0)] = 1  # double root at the rebased start
    one = real_root & (h != 0.0) & (np.abs(a) * 1e20 <= np.abs(h))
    n[one], t1[one] = 1, ta[one]
    two = real_root & (h != 0.0) & ~one
    swap = two & (np.abs(tb + t0) < np.abs(ta + t0))
    keep = two & ~swap
    n[two] = 2
    t1[keep], t2[keep] = ta[keep], tb[keep]
    t1[swap], t2[swap] = tb[swap], ta[swap]
    return t1, t2, n


def _cpu_newton(
    surface: Surface, q: F64, d: F64, seed: F64, limit: int = INTERSECT_MAX_ITER, tol: float = INTERSECT_TOL_MM
) -> tuple[F64, F64, F64, NDArray[np.int32], NDArray[np.bool_]]:
    """``newton`` of intersect.wgsl: (t, dz/dx, dz/dy, sag evaluations, converged)."""
    n = len(seed)
    t = seed.copy()
    last = np.zeros(n)
    gx_out, gy_out = np.full(n, np.nan), np.full(n, np.nan)
    iters = np.zeros(n, dtype=np.int32)
    ok = np.zeros(n, dtype=bool)
    active = np.arange(n)
    for _ in range(limit):
        if active.size == 0:
            break
        iters[active] += 1
        x = q[active, 0] + t[active] * d[active, 0]
        y = q[active, 1] + t[active] * d[active, 1]
        z_ray = q[active, 2] + t[active] * d[active, 2]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            z, gx, gy = _sag(surface, x, y)
            z, gx, gy = (np.broadcast_to(v, x.shape) for v in (z, gx, gy))
            bad = ~np.isfinite(z)
            den = d[active, 2] - gx * d[active, 0] - gy * d[active, 1]
            g = z_ray - z
            dt = np.where(g == 0.0, 0.0, -g / den)
            noise = ROUNDOFF_FLOOR_ULPS * _EPS_F64 * (np.abs(z) + np.abs(gx * x) + np.abs(gy * y)) / np.abs(den)
            conv = ~bad & np.isfinite(dt) & (np.abs(dt) <= np.fmax(tol, noise))
        back = active[bad & (last[active] != 0.0)]
        last[back] *= 0.5
        t[back] -= last[back]
        good = ~bad & np.isfinite(dt)
        moved = active[good]
        t[moved] += dt[good]
        last[moved] = dt[good]
        gx_out[moved], gy_out[moved] = gx[good], gy[good]
        ok[active[conv]] = True
        active = active[(bad & (last[active] != 0.0)) | (good & ~conv)]
    return t, gx_out, gy_out, iters, ok


def cpu_first_forward(
    row_surface: Surface,
    quad: F64,
    extent: tuple[int, float, float, float, float],
    p: F64,
    d: F64,
    t_min: F64,
    is_last: NDArray[np.bool_],
) -> dict[str, NDArray[Any]]:
    """``first_forward`` of intersect.wgsl in f64: per ray t, local hit, gradient, ok, evaluations of the root taken."""
    n = len(p)
    out: dict[str, NDArray[Any]] = {
        "t": np.full(n, np.nan),
        "hit": np.full((n, 3), np.nan),
        "gx": np.full(n, np.nan),
        "gy": np.full(n, np.nan),
        "ok": np.zeros(n, dtype=bool),
        "iters": np.zeros(n, dtype=np.int32),
        "failed": np.zeros(n, dtype=np.int32),
    }
    t0 = -np.sum(p * d, axis=1)
    q = p + t0[:, None] * d
    exact = quad[3] > 0.5
    t1, t2, count = _cpu_quadric_seeds(quad, q, d, t0)
    if not exact:
        use_plane = (count == 0) & (d[:, 2] != 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            plane = -q[:, 2] / d[:, 2]
        t1[use_plane] = plane[use_plane]
        count[use_plane] = 1
    drop = is_last & (count == 2)
    near_is_t1 = np.abs(t1 + t0) <= np.abs(t2 + t0)
    t1[drop & near_is_t1] = t2[drop & near_is_t1]
    count[drop] = 1
    if exact:
        count[is_last & ~drop] = 0
    ext_kind, a, b, cx, cy = extent
    reach = 2.0 * max(a, b) + 1.0
    todo = np.ones(n, dtype=bool)
    for which, seeds in ((1, t1), (2, t2)):
        idx = np.flatnonzero(todo & (count >= which))
        if idx.size == 0:
            continue
        seed = seeds[idx]
        z_seed = q[idx, 2] + seed * d[idx, 2]
        on_branch = quad[2] * z_seed <= 1.0 + 1e-6
        ox = q[idx, 0] + seed * d[idx, 0] - cx
        oy = q[idx, 1] + seed * d[idx, 1] - cy
        near = ox * ox + oy * oy <= reach * reach
        idx, seed = idx[on_branch & near], seed[on_branch & near]
        if idx.size == 0:
            continue
        t, gx, gy, iters, ok = _cpu_newton(row_surface, q[idx], d[idx], seed)
        out["failed"][idx[~ok]] += 1
        hit = q[idx] + t[:, None] * d[idx]
        dx, dy = hit[:, 0] - cx, hit[:, 1] - cy
        inside = (np.abs(dx) <= a) & (np.abs(dy) <= b) if ext_kind == EXT_RECT else dx * dx + dy * dy <= a * a
        accept = ok & (t + t0[idx] > t_min[idx]) & inside
        taken = idx[accept]
        out["t"][taken] = t[accept] + t0[taken]
        out["hit"][taken] = hit[accept]
        out["gx"][taken], out["gy"][taken] = gx[accept], gy[accept]
        out["ok"][taken] = True
        out["iters"][taken] = iters[accept]
        todo[taken] = False
    return out


@dataclass
class CpuTrace:
    """Events of ``cpu_trace``: one per interaction and per child, as in the GPU's event buffer."""

    root: NDArray[np.uint32]
    sig: NDArray[np.uint32]
    code: NDArray[np.uint32]
    depth: NDArray[np.uint32]
    pos: F64
    dir: F64
    opl: F64
    power: F64
    counters: dict[str, int] = field(default_factory=dict)


def _next_sig(sig: NDArray[np.uint32], code: NDArray[np.uint32] | int) -> NDArray[np.uint32]:
    value = (np.asarray(sig, np.uint64) ^ np.asarray(code, np.uint64)) * np.uint64(SIG_PRIME)
    return (value & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def signature_of(codes: Iterable[int]) -> int:
    """The path signature of a sequence of event codes; both tracers build it this way."""
    sig = SIG_INIT
    for code in codes:
        sig = ((sig ^ code) * SIG_PRIME) & 0xFFFFFFFF
    return sig


def surface_code(index: int | NDArray[Any], variant: int) -> Any:
    """The event code of ``variant`` at surface ``index``."""
    return (np.asarray(index, np.uint32) << 2) | variant


def _sphere_exit(p: F64, d: F64, sphere: F64) -> F64:
    v = p - sphere[:, :3]
    b = np.sum(v * d, axis=1)
    disc = b * b - (np.sum(v * v, axis=1) - sphere[:, 3] ** 2)
    with np.errstate(invalid="ignore"):
        t = np.where(disc <= 0.0, 0.0, np.maximum(-b + np.sqrt(np.maximum(disc, 0.0)), 0.0))
    return t


@dataclass
class _Generation:
    """One generation's rays in ``cpu_trace`` and the two things every interaction ends in: an event and a child."""

    p: F64
    d: F64
    state: dict[str, NDArray[Any]]
    depth: int
    max_depth: int
    min_power: float
    counters: dict[str, int]
    events: list[dict[str, NDArray[Any]]]
    children: list[dict[str, NDArray[Any]]] = field(default_factory=list)

    def event(self, ix: NDArray[Any], where: F64, opl: F64, out: F64, power: F64, sig: NDArray[Any], code: Any) -> None:
        size = len(ix)
        self.events.append(
            {
                "root": self.state["root"][ix],
                "sig": sig,
                "code": np.broadcast_to(np.asarray(code, np.uint32), (size,)).copy(),
                "depth": np.full(size, self.depth, dtype=np.uint32),
                "pos": where,
                "dir": out,
                "opl": opl,
                "power": power,
            }
        )

    def spawn(
        self,
        ix: NDArray[Any],
        where: F64,
        opl: F64,
        out: F64,
        n: F64,
        sig: NDArray[Any],
        last: int,
        section: NDArray[Any],
        power: F64,
    ) -> None:
        keep = power >= self.min_power
        self.counters["low_power"] += int(np.count_nonzero(~keep))
        if self.depth + 1 >= self.max_depth:
            self.counters["depth_limited"] += int(np.count_nonzero(keep))
            return
        if not keep.any():
            return
        self.children.append(
            {
                "p": where[keep],
                "d": out[keep],
                "opl": opl[keep],
                "n": n[keep],
                "root": self.state["root"][ix][keep],
                "sig": sig[keep],
                "last": np.full(int(keep.sum()), last, dtype=np.int64),
                "sec": section[keep].astype(np.int64),
                "power": power[keep],
            }
        )


def _cpu_nearest(gen: _Generation, table: FastTable, quads: F64, t_eps: float) -> dict[str, NDArray[Any]]:
    """For each ray the nearest surface: index (-1 for none), t, local hit, gradient, evaluations of the root."""
    p, d, state = gen.p, gen.d, gen.state
    count = len(p)
    best: dict[str, NDArray[Any]] = {
        "t": np.full(count, np.inf),
        "index": np.full(count, -1, dtype=np.int64),
        "hit": np.full((count, 3), np.nan),
        "gx": np.full(count, np.nan),
        "gy": np.full(count, np.nan),
        "iters": np.zeros(count, dtype=np.int32),
    }
    bound = table.bound
    for i, row in enumerate(table.rows):
        v = bound[i, :3] - p
        along = np.sum(v * d, axis=1)
        side = v - along[:, None] * d
        near = (
            (along + bound[i, 3] >= -t_eps)
            & (along - bound[i, 3] <= best["t"])
            & (np.sum(side * side, axis=1) <= bound[i, 3] ** 2)
        )
        ix = np.flatnonzero(near)
        if ix.size == 0:
            continue
        p_l = (p[ix] - row.origin) @ row.rotation
        d_l = d[ix] @ row.rotation
        is_last = state["last"][ix] == i
        hit = cpu_first_forward(row.surface, quads[i], row.extent, p_l, d_l, np.where(is_last, t_eps, -t_eps), is_last)
        gen.counters["newton_failed"] += int(hit["failed"].sum())
        better = hit["ok"] & (hit["t"] < best["t"][ix])
        taken = ix[better]
        for key in ("t", "hit", "gx", "gy", "iters"):
            best[key][taken] = hit[key][better]
        best["index"][taken] = i
    gen.counters["max_newton"] = max(gen.counters["max_newton"], int(best["iters"].max(initial=0)))
    return best


def _cpu_no_hit(gen: _Generation, ix: NDArray[Any], part_bound: F64, escape_len: float) -> None:
    """Rays with no surface ahead: in glass rim_absorbed, on the part's bounding sphere; in air they leave the scene."""
    p, d, state = gen.p, gen.d, gen.state
    glass = state["sec"][ix] != AIR
    rim, leave = ix[glass], ix[~glass]
    if rim.size:
        t_end = np.zeros(rim.size)
        has_last = state["last"][rim] != NO_SURFACE
        t_end[has_last] = _sphere_exit(p[rim[has_last]], d[rim[has_last]], part_bound[state["last"][rim[has_last]]])
        gen.event(
            rim,
            p[rim] + t_end[:, None] * d[rim],
            state["opl"][rim] + state["n"][rim] * t_end,
            d[rim],
            state["power"][rim],
            _next_sig(state["sig"][rim], CODE_RIM_NONE),
            CODE_RIM_NONE,
        )
        gen.counters["rim_absorbed"] += rim.size
    if leave.size:
        gen.event(
            leave,
            p[leave] + escape_len * d[leave],
            state["opl"][leave] + state["n"][leave] * escape_len,
            d[leave],
            state["power"][leave],
            _next_sig(state["sig"][leave], CODE_ESCAPE),
            CODE_ESCAPE,
        )
        gen.counters["escaped"] += leave.size


def _cpu_interact(
    gen: _Generation, i: int, row: TableSurface, ix: NDArray[Any], best: dict[str, NDArray[Any]], part_bound: F64
) -> None:
    """Rays ``ix`` whose nearest surface is ``row``: the switch at the end of ``trace_bounce``."""
    state = gen.state
    hit_l = best["hit"][ix]
    hit_g = row.origin + hit_l @ row.rotation.T
    normal = _normals(np.column_stack([best["gx"][ix], best["gy"][ix]])) @ row.rotation.T
    d = gen.d[ix]
    t = best["t"][ix]
    opl_hit = state["opl"][ix] + state["n"][ix] * t
    to_plus = np.sum(d * normal, axis=1) >= 0.0
    sec_arrive = np.where(to_plus, row.sec_minus, row.sec_plus)
    sec_leave = np.where(to_plus, row.sec_plus, row.sec_minus)
    n1 = np.where(to_plus, row.n_minus, row.n_plus)
    n2 = np.where(to_plus, row.n_plus, row.n_minus)
    n, sec, power, sig = state["n"][ix], state["sec"][ix], state["power"][ix], state["sig"][ix]

    def stop(pick: NDArray[np.bool_], code: Any) -> None:
        gen.event(ix[pick], hit_g[pick], opl_hit[pick], d[pick], power[pick], _next_sig(sig[pick], code), code)

    def emit(
        pick: NDArray[np.bool_],
        code: Any,
        out: F64,
        section: NDArray[Any],
        *,
        new_n: F64 | None = None,
        scale: float = 1.0,
        opl: F64 | None = None,
    ) -> None:
        child = _next_sig(sig[pick], code)
        path = opl_hit[pick] if opl is None else opl
        weight = power[pick] * scale
        gen.event(ix[pick], hit_g[pick], path, out, weight, child, code)
        gen.spawn(ix[pick], hit_g[pick], path, out, n[pick] if new_n is None else new_n, child, i, section, weight)

    wrong = sec_arrive != sec
    stopped = surface_code(i, V_STOPPED)
    in_glass = wrong & (sec != AIR)
    if in_glass.any():
        w = ix[in_glass]
        t_end = t[in_glass].copy()
        has_last = state["last"][w] != NO_SURFACE
        t_end[has_last] = _sphere_exit(gen.p[w[has_last]], gen.d[w[has_last]], part_bound[state["last"][w[has_last]]])
        gen.event(
            w,
            gen.p[w] + t_end[:, None] * gen.d[w],
            state["opl"][w] + state["n"][w] * t_end,
            gen.d[w],
            power[in_glass],
            _next_sig(sig[in_glass], stopped),
            stopped,
        )
        gen.counters["rim_absorbed"] += w.size
    in_air = wrong & (sec == AIR)
    if in_air.any():
        stop(in_air, stopped)
        gen.counters["medium_mismatch"] += int(in_air.sum())
    go = ~wrong
    if row.aperture is not None and go.any():
        passed = aperture_pass(make_surface(0, apertures=(row.aperture,)), hit_l[:, 0], hit_l[:, 1])
        blocked = go & ~passed
        if blocked.any():
            stop(blocked, surface_code(i, V_ABSORB))
            gen.counters["vignetted"] += int(blocked.sum())
        go &= passed
    if not go.any():
        return
    through, reflected = surface_code(i, V_THROUGH), surface_code(i, V_REFLECT)
    if row.interaction == INT_ABSORB:
        stop(go, surface_code(i, V_ABSORB))
        gen.counters["absorbed"] += int(go.sum())
    elif row.interaction == INT_MIRROR:
        emit(go, reflected, _reflect(d[go], normal[go]), sec[go])
    elif row.interaction == INT_SPLIT:
        emit(go, through, d[go], sec[go], scale=1.0 - row.split_r)
        emit(go, reflected, _reflect(d[go], normal[go]), sec[go], scale=row.split_r)
    elif row.interaction == INT_PARAXIAL:
        out = deflect(row.surface, hit_l[go], d[go] @ row.rotation, 1.0) @ row.rotation.T
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        inv_f = 1.0 / dict(row.surface.parm)[PARAXIAL_FOCAL_PARM]
        lens_opl = -0.5 * inv_f * (hit_l[go, 0] ** 2 + hit_l[go, 1] ** 2)
        emit(go, through, out, sec_leave[go], opl=opl_hit[go] + lens_opl)
    elif row.n_minus == row.n_plus:
        emit(go, through, d[go], sec_leave[go])
    else:
        for plus_side in (True, False):  # _refract takes one n1, n2 per call
            pick = np.flatnonzero(go & (to_plus == plus_side))
            if pick.size == 0:
                continue
            out, tir = _refract(d[pick], normal[pick], n1[pick[0]], n2[pick[0]])
            mask = np.zeros(len(ix), dtype=bool)
            mask[pick[~tir]] = True
            if mask.any():
                emit(mask, through, out[~tir], sec_leave[mask], new_n=n2[mask])
            mask = np.zeros(len(ix), dtype=bool)
            mask[pick[tir]] = True
            if mask.any():
                emit(mask, reflected, _reflect(d[mask], normal[mask]), sec[mask])
                gen.counters["tir"] += int(mask.sum())


def cpu_trace(
    table: FastTable,
    pos: F64,
    direction: F64,
    *,
    n0: float = 1.0,
    section0: int = AIR,
    max_depth: int = MAX_DEPTH,
    min_power: float = MIN_POWER,
    escape_len: float = ESCAPE_MM,
    t_eps: float = T_EPS_F64,
) -> CpuTrace:
    """``trace.wgsl`` in numpy f64, generation by generation. ``pos`` and ``direction`` are (N, 3) f64."""
    quads = table.arrays()["quad"]
    n = len(pos)
    p = np.asarray(pos, np.float64).copy()
    d = np.asarray(direction, np.float64).copy()
    state: dict[str, NDArray[Any]] = {
        "opl": np.zeros(n),
        "n": np.full(n, n0, dtype=np.float64),
        "root": np.arange(n, dtype=np.uint32),
        "sig": np.full(n, SIG_INIT, dtype=np.uint32),
        "last": np.full(n, NO_SURFACE, dtype=np.int64),
        "sec": np.full(n, section0, dtype=np.int64),
        "power": np.ones(n, dtype=np.float64),
    }
    counters = dict.fromkeys(COUNTER_NAMES, 0)
    counters["rays_traced"] = n
    events: list[dict[str, NDArray[Any]]] = []
    for depth in range(max_depth):
        gen = _Generation(p, d, state, depth, max_depth, min_power, counters, events)
        best = _cpu_nearest(gen, table, quads, t_eps)
        _cpu_no_hit(gen, np.flatnonzero(best["index"] < 0), table.part_bound, escape_len)
        for i in np.unique(best["index"][best["index"] >= 0]):
            i = int(i)
            _cpu_interact(gen, i, table.rows[i], np.flatnonzero(best["index"] == i), best, table.part_bound)
        if not gen.children:
            break
        p = np.concatenate([r["p"] for r in gen.children])
        d = np.concatenate([r["d"] for r in gen.children])
        state = {key: np.concatenate([r[key] for r in gen.children]) for key in state}
        counters["rays_traced"] += len(p)
        counters["max_generation"] = max(counters["max_generation"], len(p))
    joined = {key: np.concatenate([e[key] for e in events]) for key in events[0]}
    counters["event_count"] = len(joined["root"])
    return CpuTrace(**joined, counters=counters)


def compare_events(gpu: NDArray[Any], cpu: CpuTrace, wl_um: float) -> dict[str, Any]:
    """Errors of GPU events against CPU events, matched by (root id, signature). Works per path for the OPL mean.

    Returns ``pos_max_mm``, ``pos_p99_mm``, ``dir_max``, ``opl_rms_waves`` and ``opl_max_waves`` (after removing, per
    (signature, code), the mean OPL error: what a wavefront sees), the same before removal (``opl_raw_*``), and the
    signature agreement over terminal paths and over events. Escape end points are reported apart
    (``escape_pos_max_mm``) because they are not physical hits. ``terminal_agreement`` = |both| / |either| over (root,
    terminal signature).
    """
    key_gpu = (np.asarray(gpu["tag"][:, 0], np.uint64) << np.uint64(32)) | np.asarray(gpu["tag"][:, 1], np.uint64)
    key_cpu = (cpu.root.astype(np.uint64) << np.uint64(32)) | cpu.sig.astype(np.uint64)
    order_g, order_c = np.argsort(key_gpu), np.argsort(key_cpu)
    both, ig, ic = np.intersect1d(key_gpu[order_g], key_cpu[order_c], return_indices=True)
    ig, ic = order_g[ig], order_c[ic]
    union = len(np.union1d(key_gpu, key_cpu))
    code = cpu.code[ic]
    pos_g = np.asarray(gpu["pos_opl"][ig, :3], np.float64)
    dir_g = np.asarray(gpu["dir_power"][ig, :3], np.float64)
    opl_g = np.asarray(gpu["pos_opl"][ig, 3], np.float64)
    dpos = np.linalg.norm(pos_g - cpu.pos[ic], axis=1)
    ddir = np.linalg.norm(dir_g - cpu.dir[ic], axis=1)
    dopl = opl_g - cpu.opl[ic]
    physical = code != CODE_ESCAPE
    wl_mm = wl_um * 1e-3
    groups = np.unique(
        np.column_stack([cpu.sig[ic].astype(np.int64), code.astype(np.int64)]), axis=0, return_inverse=True
    )[1].ravel()
    means = np.bincount(groups, weights=dopl) / np.bincount(groups)
    removed = dopl - means[groups]
    term_cpu = key_cpu[_terminal_mask(cpu.code)]
    term_gpu = key_gpu[_terminal_mask(gpu["tag"][:, 2])]
    term_both = len(np.intersect1d(term_cpu, term_gpu))
    term_union = len(np.union1d(term_cpu, term_gpu))

    def stat(values: NDArray[Any], mask: NDArray[np.bool_] | None = None) -> float:
        picked = values if mask is None else values[mask]
        return float(np.max(np.abs(picked))) if picked.size else 0.0

    by_code = {
        int(value): {
            "n": int(np.count_nonzero(code == value)),
            "pos_max_mm": stat(dpos, code == value),
            "dir_max": stat(ddir, code == value),
        }
        for value in np.unique(code)
    }
    return {
        "by_code": by_code,
        "n_gpu_events": int(len(key_gpu)),
        "n_cpu_events": int(len(key_cpu)),
        "n_matched": int(len(both)),
        "event_agreement": float(len(both) / max(union, 1)),
        "terminal_agreement": float(term_both / max(term_union, 1)),
        "n_terminal_cpu": int(len(term_cpu)),
        "n_terminal_gpu": int(len(term_gpu)),
        "n_terminal_only_cpu": int(len(np.setdiff1d(term_cpu, term_gpu))),
        "n_terminal_only_gpu": int(len(np.setdiff1d(term_gpu, term_cpu))),
        "pos_max_mm": stat(dpos, physical),
        "pos_p99_mm": float(np.percentile(dpos[physical], 99)) if physical.any() else 0.0,
        "pos_rms_mm": float(np.sqrt(np.mean(dpos[physical] ** 2))) if physical.any() else 0.0,
        "escape_pos_max_mm": stat(dpos, ~physical),
        "dir_max": stat(ddir),
        "opl_rms_waves": float(np.sqrt(np.mean(removed[physical] ** 2))) / wl_mm if physical.any() else 0.0,
        "opl_max_waves": stat(removed, physical) / wl_mm,
        "opl_raw_rms_waves": float(np.sqrt(np.mean(dopl[physical] ** 2))) / wl_mm if physical.any() else 0.0,
        "opl_raw_max_waves": stat(dopl, physical) / wl_mm,
        "nonzero_pos_fraction": float(np.mean(dpos > 0.0)) if dpos.size else 0.0,
    }


def _terminal_mask(code: NDArray[Any]) -> NDArray[np.bool_]:
    """Events that end a path: escape, rim, mismatch, detector, aperture. A path cut by a limit does not count."""
    code = np.asarray(code, np.uint32)
    variant = code & 3
    return (code >= CODE_ESCAPE) | (variant == V_ABSORB) | (variant == V_STOPPED)


# ---- GPU ----------------------------------------------------------------------


def _struct_dtype(fields: Sequence[tuple[str, str]], real: str) -> np.dtype[Any]:
    """numpy dtype of a WGSL struct made of vec4<real> (``r4``) and vec4<u32> (``u4``) members, by the WGSL layout."""
    float_type = _real_type(real)
    size_r = 4 * np.dtype(float_type).itemsize
    names, formats, offsets = [], [], []
    offset = 0
    align = 16
    for name, code in fields:
        size = size_r if code == "r4" else 16
        align = max(align, size)
        offset = (offset + size - 1) // size * size
        names.append(name)
        formats.append((float_type, (4,)) if code == "r4" else (np.uint32, (4,)))
        offsets.append(offset)
        offset += size
    itemsize = (offset + align - 1) // align * align
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})


def surface_dtype(real: str = "f32") -> np.dtype[Any]:
    """The WGSL ``Surface`` row."""
    names = (
        "rot0",
        "rot1",
        "rot2",
        "origin_lo",
        "bound",
        "part_bound",
        "shape",
        "quad",
        "coef0",
        "coef1",
        "extent",
        "aperture",
        "aperture2",
        "optics",
    )
    return _struct_dtype([*((n, "r4") for n in names), ("ids0", "u4"), ("ids1", "u4")], real)


def ray_dtype(real: str = "f32") -> np.dtype[Any]:
    """The WGSL ``Ray``."""
    return _struct_dtype([("pos_opl", "r4"), ("dir_n", "r4"), ("tag", "u4")], real)


def event_dtype(real: str = "f32") -> np.dtype[Any]:
    """The WGSL ``Event``."""
    return _struct_dtype([("pos_opl", "r4"), ("dir_power", "r4"), ("tag", "u4")], real)


def params_dtype(real: str = "f32") -> np.dtype[Any]:
    """The WGSL ``Params``."""
    return _struct_dtype([("u0", "u4"), ("u1", "u4"), ("u2", "u4"), ("r0", "r4"), ("r1", "r4")], real)


def pack_surfaces(arrays: dict[str, NDArray[Any]], real: str = "f32") -> NDArray[Any]:
    """GPU rows of a table's ``arrays()``. Rounds to ``real``; the origin's residual goes to ``origin_lo``, locally."""
    float_type = _real_type(real)
    m = len(arrays["origin"])
    out = np.zeros(m, dtype=surface_dtype(real))
    hi = arrays["origin"].astype(float_type)
    for axis in range(3):
        name = f"rot{axis}"
        out[name][:, :3] = arrays["rot"][:, axis, :]
        out[name][:, 3] = hi[:, axis]
    out["origin_lo"][:, :3] = np.einsum("nij,nj->ni", arrays["rot"], arrays["origin"] - hi.astype(np.float64))
    bound = arrays["bound"].copy()
    part_bound = arrays["part_bound"].copy()
    if real == "f32":
        bound[:, 3] = bound[:, 3] * (1.0 + _F32_PAD_REL) + _F32_PAD_ABS
    out["bound"] = bound
    out["part_bound"] = part_bound
    out["shape"] = arrays["shape"]
    out["shape"][:, 3] = RIM_ULPS * float(np.finfo(float_type).eps)
    out["quad"] = arrays["quad"]
    out["coef0"] = arrays["coef"][:, :4]
    out["coef1"] = arrays["coef"][:, 4:]
    out["extent"] = arrays["extent"]
    out["aperture"] = arrays["aperture"]
    out["aperture2"] = arrays["aperture2"]
    out["optics"] = arrays["optics"]
    out["ids0"] = arrays["ids"][:, :4]
    out["ids1"] = arrays["ids"][:, 4:]
    return out


def load_wgsl(*names: str, real: str = "f32", sources: dict[str, str] | None = None) -> str:
    """Concatenate ``shaders/<name>.wgsl`` in order; ``real="f64"`` swaps the alias. ``sources`` overrides by name."""
    parts = []
    for name in names:
        text = (sources or {}).get(name)
        parts.append((SHADER_DIR / f"{name}.wgsl").read_text(encoding="utf-8") if text is None else text)
    code = "\n".join(parts)
    if real != "f32":
        if "alias real = f32;" not in code:
            raise ValueError("the shader source has no 'alias real = f32;' line to swap")
        code = code.replace("alias real = f32;", f"alias real = {real};")
    return code


def acquire_device(
    *,
    software: bool = False,
    backend: str | None = None,
    required_features: Sequence[str] = (),
) -> wgpu.GPUDevice:
    """A headless device with the adapter's buffer limits; call it inside ``common.gpu_exclusive()``.

    Real adapter, else software adapter. No adapter at all raises with the reason (plan 381: never a skip). ``backend``
    (``Vulkan``, ``D3D12``) picks among the enumerated adapters; ``software=True`` asks for the fallback adapter.
    """
    import wgpu as wgpu_module

    adapter = None
    if backend is not None:
        adapters = wgpu_module.gpu.enumerate_adapters_sync()
        kept = [a for a in adapters if a.info["backend_type"] == backend and a.info["adapter_type"] != "CPU"]
        if software:
            kept = [a for a in adapters if a.info["adapter_type"] == "CPU" and a.info["backend_type"] == backend]
        if not kept:
            raise RuntimeError(f"no {backend} adapter (software={software}); present: {[a.info for a in adapters]}")
        adapter = kept[0]
    else:
        try:
            adapter = wgpu_module.gpu.request_adapter_sync(
                power_preference="high-performance", force_fallback_adapter=software
            )
        except RuntimeError:
            adapter = None
        if adapter is None and not software:
            try:
                adapter = wgpu_module.gpu.request_adapter_sync(force_fallback_adapter=True)
            except RuntimeError:
                adapter = None
    if adapter is None:
        raise RuntimeError("no GPU adapter at all, not even a software one: FastRays cannot run on this machine")
    limits = {
        "max_storage_buffer_binding_size": min(2**31 - 4, adapter.limits["max-storage-buffer-binding-size"]),
        "max_buffer_size": min(2**32 - 4, adapter.limits["max-buffer-size"]),
    }
    return adapter.request_device_sync(required_features=list(required_features), required_limits=limits)


def _params_bytes(
    real: str,
    *,
    n_surfaces: int = 0,
    n_rays: int = 0,
    n_display: int = 0,
    max_rays: int = 0,
    max_segments: int = 0,
    segment_stride: int = 3,
    max_events: int = 0,
    max_depth: int = 0,
    newton_limit: int = NEWTON_LIMIT,
    probe_surface: int = 0,
    probe_mode: int = 0,
    n_points: int = 0,
    t_eps: float = 0.0,
    tol: float = 0.0,
    ulps_eps: float = 0.0,
    escape_len: float = ESCAPE_MM,
    min_power: float = MIN_POWER,
    probe_t_min: float = 0.0,
) -> bytes:
    params = np.zeros(1, dtype=params_dtype(real))
    params["u0"][0] = (n_surfaces, n_rays, n_display, max_rays)
    params["u1"][0] = (max_segments, segment_stride, max_events, max_depth)
    params["u2"][0] = (newton_limit, probe_surface, probe_mode, n_points)
    params["r0"][0] = (t_eps, tol, ulps_eps, escape_len)
    params["r1"][0] = (min_power, probe_t_min, 0.0, 0.0)
    return params.tobytes()


class SagProbe:
    """Evaluate the WGSL sag and intersection on given points, for comparison with CPU f64. Inside ``gpu_exclusive``."""

    def __init__(
        self,
        device: wgpu.GPUDevice,
        table: FastTable | dict[str, NDArray[Any]],
        *,
        real: str = "f32",
        sources: dict[str, str] | None = None,
    ) -> None:
        import wgpu as wgpu_module

        self._wgpu = wgpu_module
        self.device = device
        self.real = real
        self.arrays = table.arrays() if isinstance(table, FastTable) else table
        self._tolerances = _tolerances(real)
        code = load_wgsl("types", "sag", "intersect", "probe", real=real, sources=sources)
        module = device.create_shader_module(code=code)
        self._pipe_sag = device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "probe_sag"}
        )
        self._pipe_hit = device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "probe_hit"}
        )
        self._surfaces = device.create_buffer_with_data(
            data=pack_surfaces(self.arrays, real).tobytes(), usage=wgpu_module.BufferUsage.STORAGE
        )

    def _storage(self, data: bytes) -> Any:
        return self.device.create_buffer_with_data(data=data, usage=self._wgpu.BufferUsage.STORAGE)

    def _output(self, size: int) -> Any:
        usage = self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_SRC
        return self.device.create_buffer(size=size, usage=usage)

    def _run(self, pipeline: Any, entries: list[tuple[int, Any]], n: int, output: Any) -> bytes:
        bind = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": b, "resource": {"buffer": buf, "offset": 0, "size": buf.size}} for b, buf in entries],
        )
        encoder = self.device.create_command_encoder()
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups((n + 255) // 256)
        cp.end()
        self.device.queue.submit([encoder.finish()])
        return bytes(self.device.queue.read_buffer(output))

    def sag(self, surface: int, points: NDArray[Any], *, local: bool = False) -> NDArray[Any]:
        """(N, 8) of the ``real`` type: z, gx, gy, z residual, unit normal xyz, flag. ``points`` is (N, 3).

        ``local=True`` feeds (x, y, z) as local coordinates, ``False`` as global ones, carried by the f32 frame."""
        float_type = _real_type(self.real)
        n = len(points)
        pts = np.zeros((n, 4), dtype=float_type)
        pts[:, :3] = points
        params = self.device.create_buffer_with_data(
            data=_params_bytes(
                self.real, probe_surface=surface, probe_mode=0 if local else 1, n_points=n, **self._tolerances
            ),
            usage=self._wgpu.BufferUsage.UNIFORM,
        )
        output = self._output(n * 8 * np.dtype(float_type).itemsize)
        raw = self._run(
            self._pipe_sag,
            [(0, params), (1, self._surfaces), (2, self._storage(pts.tobytes())), (3, output)],
            n,
            output,
        )
        return np.frombuffer(raw, dtype=float_type).reshape(n, 8)

    def hit(
        self,
        surface: int,
        pos: NDArray[Any],
        direction: NDArray[Any],
        *,
        newton_limit: int = NEWTON_LIMIT,
        t_min: float | None = None,
    ) -> NDArray[Any]:
        """(N, 12) of the ``real`` type: local hit xyz, t, unit normal xyz, flag, evaluations spent, of the root, 0, 0.

        Rays are global; ``t_min`` defaults to minus the f32 ``T_EPS``, as for a surface the ray did not just leave."""
        float_type = _real_type(self.real)
        n = len(pos)
        rays = np.zeros((n, 8), dtype=float_type)
        rays[:, :3] = pos
        rays[:, 4:7] = direction
        tol = dict(self._tolerances)
        params = self.device.create_buffer_with_data(
            data=_params_bytes(
                self.real,
                newton_limit=newton_limit,
                probe_surface=surface,
                probe_mode=1,
                n_points=n,
                probe_t_min=-tol["t_eps"] if t_min is None else t_min,
                **tol,
            ),
            usage=self._wgpu.BufferUsage.UNIFORM,
        )
        output = self._output(n * 12 * np.dtype(float_type).itemsize)
        raw = self._run(
            self._pipe_hit,
            [(0, params), (1, self._surfaces), (4, self._storage(rays.tobytes())), (5, output)],
            n,
            output,
        )
        return np.frombuffer(raw, dtype=float_type).reshape(n, 12)


class FastTracer:
    """The branching bounce tracer on one device; see the module docstring for the frame loop and the line buffer."""

    def __init__(
        self,
        device: wgpu.GPUDevice,
        *,
        max_rays: int = 1 << 20,
        max_segments: int = 200_000,
        max_events: int = 0,
        max_depth: int = 16,
        max_surfaces: int = 256,
        segment_stride: int = 3,
        segment_buffer: Any = None,
        min_power: float = MIN_POWER,
        escape_len: float = ESCAPE_MM,
        newton_limit: int = NEWTON_LIMIT,
        real: str = "f32",
        t_eps: float | None = None,
        sources: dict[str, str] | None = None,
    ) -> None:
        import wgpu as wgpu_module

        if segment_stride not in (2, 3):
            raise ValueError(f"segment_stride must be 2 or 3, got {segment_stride}")
        if not 1 <= max_depth <= 255:
            raise ValueError(f"max_depth must be in 1..255 (8 bits in the ray tag), got {max_depth}")
        self.device = device
        self.real = real
        self.max_rays = max_rays
        self.max_segments = max_segments
        self.max_events = max_events
        self.max_depth = max_depth
        self.max_surfaces = max_surfaces
        self.segment_stride = segment_stride
        self.min_power = min_power
        self.escape_len = escape_len
        self.newton_limit = newton_limit
        self._tol = _tolerances(real)
        if t_eps is not None:
            self._tol["t_eps"] = t_eps
        self._n_surfaces = 0
        self._n_rays = 0
        self._n_display = 0
        self._ray_dtype = ray_dtype(real)
        self._event_dtype = event_dtype(real)
        self._surface_dtype = surface_dtype(real)

        usage = wgpu_module.BufferUsage
        self.segment_vertices = max(max_segments, 1) * segment_stride
        self.segment_bytes = self.segment_vertices * 3 * 4
        self.segment_buffer = segment_buffer
        if segment_buffer is None:
            self.segment_buffer = device.create_buffer(
                size=self.segment_bytes, usage=usage.STORAGE | usage.COPY_SRC | usage.VERTEX, label="fast segments"
            )
        ray_bytes = max(max_rays, 1) * self._ray_dtype.itemsize
        rw = usage.STORAGE | usage.COPY_SRC | usage.COPY_DST
        self._params = device.create_buffer(
            size=self._params_dtype_size(), usage=usage.UNIFORM | usage.COPY_DST, label="fast params"
        )
        self._surfaces = device.create_buffer(
            size=max_surfaces * self._surface_dtype.itemsize,
            usage=usage.STORAGE | usage.COPY_DST,
            label="fast surfaces",
        )
        self._rays_src = device.create_buffer(size=ray_bytes, usage=rw, label="fast rays root")
        self._rays_a = device.create_buffer(size=ray_bytes, usage=rw, label="fast rays a")
        self._rays_b = device.create_buffer(size=ray_bytes, usage=rw, label="fast rays b")
        self._counters = device.create_buffer(size=len(COUNTER_NAMES) * 4, usage=rw, label="fast counters")
        self._args = device.create_buffer(size=16, usage=rw | usage.INDIRECT, label="fast args")
        self._events = device.create_buffer(
            size=max(max_events, 1) * self._event_dtype.itemsize, usage=rw, label="fast events"
        )

        trace_module = device.create_shader_module(
            code=load_wgsl("types", "sag", "intersect", "trace", real=real, sources=sources), label="fast trace"
        )
        control_module = device.create_shader_module(
            code=load_wgsl("types", "control", real=real, sources=sources), label="fast control"
        )
        self._pipe_trace = device.create_compute_pipeline(
            layout="auto", compute={"module": trace_module, "entry_point": "trace_bounce"}, label="fast trace"
        )
        self._pipe_prepare = device.create_compute_pipeline(
            layout="auto", compute={"module": control_module, "entry_point": "prepare"}, label="fast prepare"
        )
        self._pipe_clear = device.create_compute_pipeline(
            layout="auto", compute={"module": control_module, "entry_point": "clear_segments"}, label="fast clear"
        )

        def entry(binding: int, buffer: Any) -> dict[str, Any]:
            return {"binding": binding, "resource": {"buffer": buffer, "offset": 0, "size": buffer.size}}

        def trace_bind(source: Any, target: Any) -> Any:
            return device.create_bind_group(
                layout=self._pipe_trace.get_bind_group_layout(0),
                entries=[
                    entry(0, self._params),
                    entry(1, self._surfaces),
                    entry(2, source),
                    entry(3, target),
                    entry(4, self._counters),
                    entry(5, self.segment_buffer),
                    entry(6, self._events),
                    entry(7, self._args),
                ],
            )

        # generation 0 reads the roots, odd generations a -> b, even ones b -> a
        self._bind_trace = (
            trace_bind(self._rays_src, self._rays_a),
            trace_bind(self._rays_a, self._rays_b),
            trace_bind(self._rays_b, self._rays_a),
        )
        self._bind_prepare = device.create_bind_group(
            layout=self._pipe_prepare.get_bind_group_layout(0),
            entries=[entry(0, self._params), entry(1, self._counters), entry(2, self._args)],
        )
        self._bind_clear = device.create_bind_group(
            layout=self._pipe_clear.get_bind_group_layout(0),
            entries=[entry(0, self._params), entry(3, self.segment_buffer)],
        )

    def _params_dtype_size(self) -> int:
        return params_dtype(self.real).itemsize

    def _write_params(self) -> None:
        self.device.queue.write_buffer(
            self._params,
            0,
            _params_bytes(
                self.real,
                n_surfaces=self._n_surfaces,
                n_rays=self._n_rays,
                n_display=self._n_display,
                max_rays=self.max_rays,
                max_segments=self.max_segments,
                segment_stride=self.segment_stride,
                max_events=self.max_events,
                max_depth=self.max_depth,
                newton_limit=self.newton_limit,
                min_power=self.min_power,
                escape_len=self.escape_len,
                **self._tol,
            ),
        )

    def set_table(self, table: FastTable | dict[str, NDArray[Any]]) -> None:
        """Upload the surface table. Cheap enough to call on every drag frame."""
        arrays = table.arrays() if isinstance(table, FastTable) else table
        rows = pack_surfaces(arrays, self.real)
        if len(rows) > self.max_surfaces:
            raise ValueError(f"{len(rows)} surfaces exceed max_surfaces = {self.max_surfaces}")
        self.device.queue.write_buffer(self._surfaces, 0, rows.tobytes())
        self._n_surfaces = len(rows)
        self._write_params()

    def set_rays(
        self,
        pos: NDArray[Any],
        direction: NDArray[Any],
        *,
        n_display: int = 0,
        n0: float = 1.0,
        section0: int = AIR,
        power: float = 1.0,
    ) -> None:
        """Upload the root rays (f64 arrays are rounded). The first ``n_display`` roots draw their whole tree."""
        n = len(pos)
        if n > self.max_rays:
            raise ValueError(f"{n} rays exceed max_rays = {self.max_rays}")
        rays = np.zeros(n, dtype=self._ray_dtype)
        rays["pos_opl"][:, :3] = pos
        rays["dir_n"][:, :3] = direction
        rays["dir_n"][:, 3] = n0
        rays["tag"][:, 0] = np.arange(n, dtype=np.uint32)
        rays["tag"][:, 1] = SIG_INIT
        rays["tag"][:, 2] = NO_SURFACE | (section0 << 16)
        rays["tag"][:, 3] = np.frombuffer(np.float32(power).tobytes(), dtype=np.uint32)[0]
        self.device.queue.write_buffer(self._rays_src, 0, rays.tobytes())
        self._n_rays = n
        self._n_display = min(n_display, n)
        self._write_params()

    def encode(self, encoder: Any) -> None:
        """Record one whole trace into ``encoder``: no readback, no wait. Everything it needs is already uploaded."""
        self.device.queue.write_buffer(
            self._args, 0, np.array([(self._n_rays + 255) // 256, 1, 1, self._n_rays], dtype=np.uint32).tobytes()
        )
        encoder.clear_buffer(self._counters)
        cp = encoder.begin_compute_pass(label="fast rays")
        if self.max_segments > 0:
            cp.set_pipeline(self._pipe_clear)
            cp.set_bind_group(0, self._bind_clear)
            cp.dispatch_workgroups((self.segment_vertices * 3 + 255) // 256)
        for generation in range(self.max_depth):
            cp.set_pipeline(self._pipe_trace)
            cp.set_bind_group(0, self._bind_trace[0 if generation == 0 else 2 - generation % 2])
            cp.dispatch_workgroups_indirect(self._args, 0)
            cp.set_pipeline(self._pipe_prepare)
            cp.set_bind_group(0, self._bind_prepare)
            cp.dispatch_workgroups(1)
        cp.end()

    def run(self) -> None:
        """Encode and submit one trace by itself (tests, scripts, or a compute-only frame)."""
        encoder = self.device.create_command_encoder()
        self.encode(encoder)
        self.device.queue.submit([encoder.finish()])

    def wait(self) -> None:
        """Block until the GPU has finished what was submitted (a 4-byte copy and map; see the docstring's Timing)."""
        self.device.queue.read_buffer(self._args, 0, 4)

    def read_counters(self) -> dict[str, int]:
        """Every counter of ``COUNTER_NAMES`` and ``rays_traced`` (roots included). Blocks; for tests and scripts."""
        values = np.frombuffer(self.device.queue.read_buffer(self._counters), dtype=np.uint32)
        out = {name: int(v) for name, v in zip(COUNTER_NAMES, values, strict=True)}
        out["rays_traced"] = self._n_rays + out["total_rays"]
        return out

    def read_events(self) -> NDArray[Any]:
        """The events written, in claim order, as a structured array of ``event_dtype``. Blocks."""
        counters = self.read_counters()
        n = min(counters["event_count"], self.max_events)
        if n == 0:
            return np.zeros(0, dtype=self._event_dtype)
        raw = self.device.queue.read_buffer(self._events, 0, n * self._event_dtype.itemsize)
        return np.frombuffer(raw, dtype=self._event_dtype).copy()

    def read_segments(self) -> NDArray[np.float32]:
        """The line buffer as (segment capacity, stride, 3) f32, NaN in unused cells. Blocks."""
        raw = self.device.queue.read_buffer(self.segment_buffer)
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, self.segment_stride, 3).copy()
