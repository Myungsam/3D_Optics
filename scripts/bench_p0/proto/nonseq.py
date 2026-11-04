"""Non-sequential f64 ray tracer over one ZMX part: the prototype of plan §3.1 (lines 152-170, E6).

    table = build_table(system, wl_um, glass)       # one wavelength; pilot_w_mm= is needed only for the 3w rule
    tree = trace_nonseq(table, pos, dirs)           # global (N, 3) start points and unit directions
    chain = chains(tree)                            # unbranched trees: arrays per (depth, ray)
    pos, opl, t = probe_crossing(probe, p, d, opl, n)   # the image and dummy surfaces, for comparison with ``trace``

Rules of the plan's table, with the line they come from:

**Surface range** (158, F11, F35), ``surface_extents``: explicit aperture boundary, else a non-auto ``semi_diameter``,
else the value of the same glass section, else 3w of the source pilot. Auto DIAM is a ray height, never a range. The
range is centred on the aperture. A ray that hits outside the range does not interact (next root, next surface).

**Excluded surfaces** (158, 160): COORDBRK is never in the table. The ZMX image surface and air-air surfaces without an
aperture are ``Probe``s, used only to read ``trace``'s row at that surface. They cannot block or bend anything, and a
forward ray that crosses one before its sequential turn (MPD124-M01's image plane lies in front of its mirror, F11) is
not affected.

**Aperture surfaces** (159): outside the hole is blocked, limited to the part's boundary disc. For a glass surface or a
mirror the aperture is the element's range (22-155 S1: outside 2.7 mm a ray passes beside the lens). An air-air surface
(a stop) gets the part's boundary disc as its range, so outside the hole it blocks and beyond the part it does not.

**Media** (161, 162): each row knows the media on both local z sides, placed by the sequential chief ray's direction
there (``chief_sign``, from one ``trace`` of the axis ray, so a system whose axis ray fails raises ``ValueError``). A
ray whose medium differs from the arrival side's medium ends as ``medium_mismatch``.

**Rim** (163): ZMX lenses have no side wall. A ray in glass whose next valid hit is not a surface of its own glass
section (or which has none) is absorbed and counted as ``rim_absorbed``; its end point is on the section's bounding
sphere. There is no such rule in air. A chord inside the glass that crosses no surface is not modelled.

**Nearest surface** (164): smallest ``t > T_EPS`` on the surface just hit. On the next surface in part order a root with
``|t| ≤ T_EPS`` counts too (zero thickness); on any other surface it does not. "Next" follows the ray's travel: +1
after arriving from the sequential side, −1 from the other side, reversed by TIR. One ZMX is one part here. Within
``T_EPS`` of each other the surface first in travel order wins. A launch has hit nothing, so ``T_EPS`` excludes nothing
there: ``aim_chief_ray`` starts on the SURF 1 vertex plane, where the axis ray has t = 0.

**Tree** (165, 166): a node per interaction (parent, surface, interaction, amplitude, f64 OPL). Depth limit 32, power
limit 1e-6. TIR reflects, where ``trace`` fails. ``split_r`` makes a surface a splitter with both children traced
(amplitude only; Jones is p0-vector's and M1's). Fresnel splitting is not modelled in P0.

Interactions use the tracer's own ``_normals``, ``_refract``, ``_reflect``, ``deflect`` and the same order of
operations.

Not modelled or checked: double-pass ZMX files, where a surface is listed twice (none in ``tests/data/zmx``); a ray
launched backwards onto a zero-thickness pair (launches count as travel +1); parts other than one ZMX.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import RayBundle
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem, Surface
from optray.geometry.apertures import aperture_pass
from optray.geometry.frames import surface_frames
from optray.optics.paraxial_element import deflect
from optray.trace import tracer as T
from proto.roots import T_EPS, Extent, RootStats, SagBounds, forward_hits, sag_bounds

F64 = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

MAX_DEPTH = 32
MIN_POWER = 1e-6
PILOT_RANGE_W = 3.0
"""Plan line 158: without any other range a surface reaches 3w."""


class Interaction(IntEnum):
    REFRACT = 1
    THROUGH = 2  # equal media on both sides, direction copied as in trace
    MIRROR = 3
    TIR = 4
    PARAXIAL = 5
    SPLIT_T = 6
    SPLIT_R = 7
    BLOCKED = 8  # terminal: outside an aperture's hole
    RIM = 9  # terminal: rim_absorbed; surface is -1, position on the section's bounding sphere
    MISMATCH = 10  # terminal: medium_mismatch
    GRAZED = 11  # terminal: no finite normal at the hit (trace says MISSED)


@dataclass(frozen=True)
class TableRow:
    """One surface of the table: frame, media on the sequential sides, range and bounds."""

    order: int
    surface: Surface
    rot: F64
    origin: F64
    n_before: float
    n_after: float
    chief_sign: float  # +1: the sequential chief ray arrives along local +z
    extent: Extent
    extent_rule: str
    bounds: SagBounds
    section: int  # glass section, -1 for an air-air surface
    sphere_center: F64
    sphere_radius: float
    split_r: float | None = None


@dataclass(frozen=True)
class Probe:
    """A surface read only for comparison with ``trace``: the image surface or an air-air surface without aperture."""

    surface: Surface
    rot: F64
    origin: F64
    n_before: float


@dataclass(frozen=True)
class SurfaceTable:
    wl_um: float
    rows: tuple[TableRow, ...]
    probes: tuple[Probe, ...]
    n_start: float
    sections: dict[int, tuple[F64, float]]  # section -> (center, radius) of its bounding sphere
    sequence: tuple[tuple[int, str, int], ...]  # (surface index, "row" | "probe", position), the order of trace's rows


def _sections(surfaces: tuple[Surface, ...], media: tuple[float, ...]) -> dict[int, int]:
    """Glass section per surface: runs joined by a non-air gap. COORDBRK carries the medium and breaks no run."""
    out: dict[int, int] = {}
    current = -1
    count = 0
    for s in surfaces[1:]:
        if s.kind == "COORDBRK":
            continue
        before, after = media[s.index - 1], media[s.index]
        if (before != 1.0 or after != 1.0) and current < 0:
            current = count
            count += 1
        out[s.index] = current
        if after == 1.0:
            current = -1
    return out


def _is_probe(s: Surface, before: float, after: float, last: int) -> bool:
    if s.index == last:
        return True
    return s.kind != "PARAXIAL" and not s.is_mirror and not s.apertures and before == after == 1.0


def surface_extents(
    system: LensSystem, media: tuple[float, ...], *, pilot_w_mm: float | None = None
) -> dict[int, tuple[Extent, str]]:
    """Plan line 158 for every surface of the table: ``{index: (extent, rule)}``.

    Rules: ``aperture``, ``semi_diameter``, ``section``, ``3w``, and ``part_disc`` for an air-air aperture surface."""
    surfaces = system.surfaces
    sections = _sections(surfaces, media)
    last = surfaces[-1].index
    rows = [
        s for s in surfaces[1:] if s.kind != "COORDBRK" and not _is_probe(s, media[s.index - 1], media[s.index], last)
    ]

    def pilot_range(s: Surface) -> Extent:
        if pilot_w_mm is None:
            raise ValueError(f"surface {s.index} has no range: the 3w rule needs pilot_w_mm")
        return Extent("circ", PILOT_RANGE_W * pilot_w_mm, PILOT_RANGE_W * pilot_w_mm)

    own: dict[int, tuple[Extent, str]] = {}
    for s in rows:
        outer = [a for a in s.apertures if not a.obscuration]
        if outer:
            extents = [Extent(a.kind, a.a, a.b if a.kind != "circ" else a.a, a.dx, a.dy) for a in outer]
            own[s.index] = (max(extents, key=lambda e: e.bound_radius), "aperture")
        elif not s.semi_diameter_auto and s.semi_diameter > 0.0:
            own[s.index] = (Extent("circ", s.semi_diameter, s.semi_diameter), "semi_diameter")

    section_value: dict[int, Extent] = {}
    for index, (extent, _) in own.items():
        sec = sections[index]
        if sec >= 0 and (sec not in section_value or extent.bound_radius > section_value[sec].bound_radius):
            section_value[sec] = extent

    def is_stop_like(s: Surface) -> bool:
        return media[s.index - 1] == media[s.index] == 1.0 and not s.is_mirror and s.kind != "PARAXIAL"

    out: dict[int, tuple[Extent, str]] = {}
    for s in rows:
        if is_stop_like(s):
            continue
        if s.index in own:
            out[s.index] = own[s.index]
        elif sections[s.index] in section_value:
            out[s.index] = (section_value[sections[s.index]], "section")
        else:
            out[s.index] = (pilot_range(s), "3w")

    part = max((math.hypot(e.cx, e.cy) + e.bound_radius for e, _ in out.values()), default=0.0)
    for s in rows:
        if is_stop_like(s):
            extent = own[s.index][0] if s.index in own else None
            radius = max(part, 0.0 if extent is None else math.hypot(extent.cx, extent.cy) + extent.bound_radius)
            out[s.index] = (Extent("circ", radius, radius) if radius > 0.0 else pilot_range(s), "part_disc")
    return out


def _crossing_side(d_l: F64, gx: F64, gy: F64) -> F64:
    """``d·(−∂z/∂x, −∂z/∂y, 1)``: positive when a ray crosses the surface from its local −z side to its +z side.

    Not the sign of ``dz``: where the surface rises faster than the ray (a concave rim), ``dz > 0`` crosses the other
    way.
    """
    return d_l[:, 2] - gx * d_l[:, 0] - gy * d_l[:, 1]


def _chief_signs(system: LensSystem, wl_um: float, glass: GlassProvider) -> dict[int, float]:
    """Sign of the sequential chief ray's crossing at each surface (plan line 161). Apertures play no part here: a
    central obscuration must not stop the ray that places the media."""
    no_stops = dataclasses.replace(
        system, surfaces=tuple(dataclasses.replace(s, apertures=()) for s in system.surfaces)
    )
    chief = T.trace(no_stops, RayBundle(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 1.0]]), wl_um), glass)
    if not chief.valid[0]:
        raise ValueError(f"the axis ray fails at surface {int(chief.fail_surface[0])}: no chief ray to place the media")
    frames = surface_frames(system)
    out = {}
    for s in system.surfaces[1:]:
        m = np.array(frames[s.index].matrix)
        rot, origin = m[:3, :3], m[:3, 3]
        hit = (chief.pos[s.index] - origin) @ rot
        _, gx, gy = T._sag_fn(s.kind)(s, hit[:, 0], hit[:, 1])
        out[s.index] = 1.0 if _crossing_side(chief.dir[s.index - 1] @ rot, gx, gy)[0] >= 0.0 else -1.0
    return out


def build_table(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    *,
    pilot_w_mm: float | None = None,
    split_r: dict[int, float] | None = None,
) -> SurfaceTable:
    """The table of one ZMX at one wavelength. ``split_r``: reflectance of surfaces that act as splitters."""
    media = glass.indices(system, wl_um)
    frames = surface_frames(system)
    signs = _chief_signs(system, wl_um, glass)
    sections = _sections(system.surfaces, media)
    extents = surface_extents(system, media, pilot_w_mm=pilot_w_mm)
    last = system.surfaces[-1].index
    rows: list[TableRow] = []
    probes: list[Probe] = []
    sequence: list[tuple[int, str, int]] = []
    section_rows: dict[int, list[TableRow]] = {}
    for s in system.surfaces[1:]:
        if s.kind == "COORDBRK":
            continue
        m = np.array(frames[s.index].matrix)
        if not np.all(np.isfinite(m)):
            raise ValueError(f"surface {s.index} lies beyond an infinite gap")
        rot, origin = m[:3, :3], m[:3, 3]
        before, after = T._medium_before(media, s.index), media[s.index]
        if _is_probe(s, before, after, last):
            sequence.append((s.index, "probe", len(probes)))
            probes.append(Probe(s, rot, origin, before))
            continue
        extent, rule = extents[s.index]
        bounds = sag_bounds(s, extent)
        center = rot @ np.array([extent.cx, extent.cy, 0.5 * (bounds.zmin + bounds.zmax)]) + origin
        radius = math.hypot(extent.bound_radius, 0.5 * (bounds.zmax - bounds.zmin)) * (1.0 + 1e-9) + 1e-6
        row = TableRow(
            order=len(rows),
            surface=s,
            rot=rot,
            origin=origin,
            n_before=before,
            n_after=after,
            chief_sign=signs[s.index],
            extent=extent,
            extent_rule=rule,
            bounds=bounds,
            section=sections[s.index],
            sphere_center=center,
            sphere_radius=radius,
            split_r=None if split_r is None else split_r.get(s.index),
        )
        sequence.append((s.index, "row", len(rows)))
        rows.append(row)
        if row.section >= 0:
            section_rows.setdefault(row.section, []).append(row)
    spheres = {}
    for sec, members in section_rows.items():
        center = np.array([r.sphere_center for r in members]).mean(axis=0)
        spheres[sec] = (center, max(float(np.linalg.norm(r.sphere_center - center)) + r.sphere_radius for r in members))
    return SurfaceTable(wl_um, tuple(rows), tuple(probes), media[0], spheres, tuple(sequence))


@dataclass
class RayTree:
    """Nodes in creation order and per-launch counters. ``parent`` is -1 for the launch's first node."""

    parent: Ints
    ray: Ints
    depth: NDArray[np.int32]  # 1 for the first interaction
    surface: NDArray[np.int32]  # row order, -1 for a rim end
    interaction: NDArray[np.int8]
    pos: F64  # (M, 3) global
    dir: F64  # (M, 3) global, after the interaction (the incoming direction at a terminal node)
    opl: F64
    amp: F64
    rim_absorbed: NDArray[np.int32]  # per launch, like the following
    medium_mismatch: NDArray[np.int32]
    blocked: NDArray[np.int32]
    tir: NDArray[np.int32]
    exited: NDArray[np.int32]  # rays that left the part in air
    depth_cut: NDArray[np.int32]
    power_cut: NDArray[np.int32]
    grazed: NDArray[np.int32]
    exit_power: F64  # per launch: power carried out in air
    stats: RootStats = field(default_factory=RootStats)


_COUNTERS = ("rim_absorbed", "medium_mismatch", "blocked", "tir", "exited", "depth_cut", "power_cut", "grazed")


@dataclass
class _Rays:
    """The rays of one bounce."""

    ray: Ints
    parent: Ints
    depth: Ints
    p: F64
    d: F64
    opl: F64
    amp: F64
    last: Ints
    travel: Ints
    n: F64
    section: Ints


@dataclass
class _Out:
    """What one trace collects: tree nodes, counters and the rays of the next bounce."""

    n_rays: int
    max_depth: int
    min_power: float
    columns: dict[str, list[NDArray]] = field(default_factory=lambda: {f: [] for f in _NODE_FIELDS})
    count: int = 0
    counters: dict[str, NDArray[np.int32]] = field(default_factory=dict)
    exit_power: F64 = field(default_factory=lambda: np.empty(0))
    next: list[_Rays] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.counters = {name: np.zeros(self.n_rays, dtype=np.int32) for name in _COUNTERS}
        self.exit_power = np.zeros(self.n_rays)

    def count_for(self, name: str, ray: Ints) -> None:
        np.add.at(self.counters[name], ray, 1)

    def node(
        self,
        parent: Ints,
        ray: Ints,
        depth: Ints,
        surface: int,
        kind: Interaction,
        pos: F64,
        dirs: F64,
        opl: F64,
        amp: F64,
    ) -> Ints:
        """Append one node per ray; returns the node ids."""
        n = ray.size
        ids = np.arange(self.count, self.count + n, dtype=np.int64)
        self.count += n
        c = self.columns
        c["parent"].append(parent)
        c["ray"].append(ray)
        c["depth"].append(depth.astype(np.int32))
        c["surface"].append(np.full(n, surface, dtype=np.int32))
        c["interaction"].append(np.full(n, int(kind), dtype=np.int8))
        c["pos"].append(pos)
        c["dir"].append(dirs)
        c["opl"].append(opl)
        c["amp"].append(amp)
        return ids

    def tree(self, stats: RootStats) -> RayTree:
        empty = {
            "parent": np.empty(0, np.int64),
            "ray": np.empty(0, np.int64),
            "depth": np.empty(0, np.int32),
            "surface": np.empty(0, np.int32),
            "interaction": np.empty(0, np.int8),
            "pos": np.empty((0, 3)),
            "dir": np.empty((0, 3)),
            "opl": np.empty(0),
            "amp": np.empty(0),
        }
        nodes = {name: np.concatenate(c) if (c := self.columns[name]) else empty[name] for name in _NODE_FIELDS}
        return RayTree(**nodes, **self.counters, exit_power=self.exit_power, stats=stats)


_NODE_FIELDS = ("parent", "ray", "depth", "surface", "interaction", "pos", "dir", "opl", "amp")


def _candidates(row: TableRow, p: F64, d: F64) -> Ints:
    """Rays whose line meets the row's bounding sphere with its far side ahead (plan line 164, prefilter)."""
    oc = row.sphere_center - p
    b = np.sum(oc * d, axis=1)
    oc2 = np.sum(oc * oc, axis=1)
    h2 = oc2 - b * b
    r2 = row.sphere_radius * row.sphere_radius
    slack = 8.0 * T._EPS * oc2
    return np.flatnonzero((h2 <= r2 + slack) & (b + np.sqrt(np.maximum(r2 - h2, 0.0)) >= -T_EPS))


def _sphere_exit(center: F64, radius: float, p: F64, d: F64) -> F64:
    oc = center - p
    b = np.sum(oc * d, axis=1)
    h2 = np.sum(oc * oc, axis=1) - b * b
    return np.maximum(b + np.sqrt(np.maximum(radius * radius - h2, 0.0)), 0.0)


def trace_nonseq(
    table: SurfaceTable,
    pos: F64,
    dirs: F64,
    *,
    opl: F64 | None = None,
    amp: F64 | None = None,
    max_depth: int = MAX_DEPTH,
    min_power: float = MIN_POWER,
) -> RayTree:
    """Trace rays through the table until they leave, end or hit a limit (see the module docstring)."""
    n_rays = pos.shape[0]
    rows = table.rows
    row_section = np.array([r.section for r in rows] + [-2], dtype=np.int64)  # index -1 means no hit
    out = _Out(n_rays, max_depth, min_power)
    stats = RootStats()
    start_section = next((r.section for r in rows), -1) if table.n_start != 1.0 else -1
    rays = _Rays(
        ray=np.arange(n_rays, dtype=np.int64),
        parent=np.full(n_rays, -1, dtype=np.int64),
        depth=np.zeros(n_rays, dtype=np.int64),
        p=np.asarray(pos, dtype=np.float64).copy(),
        d=np.asarray(dirs, dtype=np.float64).copy(),
        opl=np.zeros(n_rays) if opl is None else np.asarray(opl, dtype=np.float64).copy(),
        amp=np.ones(n_rays) if amp is None else np.asarray(amp, dtype=np.float64).copy(),
        last=np.full(n_rays, -1, dtype=np.int64),
        travel=np.ones(n_rays, dtype=np.int64),
        n=np.full(n_rays, table.n_start),
        section=np.full(n_rays, start_section, dtype=np.int64),
    )
    while rays.ray.size:
        best_t, best_s, best_hit, best_grad = _nearest(rows, rays, stats)
        no_hit = best_s < 0
        in_glass = rays.section >= 0
        rim = in_glass & (no_hit | (row_section[best_s] != rays.section))

        idx = np.flatnonzero(~in_glass & no_hit)
        if idx.size:
            out.count_for("exited", rays.ray[idx])
            np.add.at(out.exit_power, rays.ray[idx], rays.amp[idx] * rays.amp[idx])

        idx = np.flatnonzero(rim)
        if idx.size:
            _absorb_at_rim(table, rays, idx, out)

        for row in rows:
            idx = np.flatnonzero((best_s == row.order) & ~rim)
            if idx.size == 0:
                continue
            d_l = rays.d[idx] @ row.rot
            sequential = _crossing_side(d_l, best_grad[idx, 0], best_grad[idx, 1]) * row.chief_sign > 0.0
            for side in (True, False):
                group = sequential == side
                if group.any():
                    n1, n2, step = (row.n_before, row.n_after, 1) if side else (row.n_after, row.n_before, -1)
                    _interact(row, rays, idx[group], d_l[group], n1, n2, step, best_t, best_hit, best_grad, out)

        if not out.next:
            break
        fields = [f.name for f in dataclasses.fields(_Rays)]
        rays = _Rays(**{name: np.concatenate([getattr(part, name) for part in out.next]) for name in fields})
        out.next = []
    return out.tree(stats)


def _nearest(rows: tuple[TableRow, ...], rays: _Rays, stats: RootStats) -> tuple[F64, Ints, F64, F64]:
    """Plan line 164: the nearest valid hit of each ray over all rows; surface -1 and t = inf where there is none."""
    m = rays.ray.size
    best_t = np.full(m, np.inf)
    best_s = np.full(m, -1, dtype=np.int64)
    best_hit = np.full((m, 3), np.nan)
    best_grad = np.full((m, 2), np.nan)
    for row in rows:
        cand = _candidates(row, rays.p, rays.d)
        if cand.size == 0:
            continue
        p_l = (rays.p[cand] - row.origin) @ row.rot
        d_l = rays.d[cand] @ row.rot
        open_side = (rays.last[cand] < 0) | (rays.last[cand] + rays.travel[cand] == row.order)
        hits = forward_hits(
            row.surface,
            p_l,
            d_l,
            row.extent,
            row.bounds,
            t_min=np.where(open_side, -T_EPS, T_EPS),
            t_max=best_t[cand] + T_EPS,
            stats=stats,
        )
        t = hits.t[:, 0]
        with np.errstate(invalid="ignore"):
            better = (t < best_t[cand] - T_EPS) | ((np.abs(t - best_t[cand]) <= T_EPS) & (rays.travel[cand] < 0))
        won = cand[better]
        best_t[won], best_s[won] = t[better], row.order
        best_hit[won], best_grad[won] = hits.hit[better, 0], hits.grad[better, 0]
    return best_t, best_s, best_hit, best_grad


def _absorb_at_rim(table: SurfaceTable, rays: _Rays, idx: Ints, out: _Out) -> None:
    """Plan line 163: the ray ends on its glass section's bounding sphere."""
    out.count_for("rim_absorbed", rays.ray[idx])
    t_end = np.empty(idx.size)
    for section in np.unique(rays.section[idx]):
        group = rays.section[idx] == section
        center, radius = table.sections[section]
        t_end[group] = _sphere_exit(center, radius, rays.p[idx[group]], rays.d[idx[group]])
    out.node(
        rays.parent[idx],
        rays.ray[idx],
        rays.depth[idx] + 1,
        -1,
        Interaction.RIM,
        rays.p[idx] + t_end[:, None] * rays.d[idx],
        rays.d[idx],
        rays.opl[idx] + rays.n[idx] * t_end,
        rays.amp[idx],
    )


def _interact(
    row: TableRow,
    rays: _Rays,
    idx: Ints,
    d_l: F64,
    n1: float,
    n2: float,
    step: int,
    best_t: F64,
    best_hit: F64,
    best_grad: F64,
    out: _Out,
) -> None:
    """Apply one surface to the rays ``idx``, all arriving from the same side: from medium ``n1`` toward ``n2``."""
    s = row.surface
    rot = row.rot
    ray = rays.ray[idx]
    parent = rays.parent[idx]
    d_g = rays.d[idx]
    amp = rays.amp[idx]
    hit = best_hit[idx]
    grad = best_grad[idx]
    depth = rays.depth[idx] + 1
    hit_g = hit @ rot.T + row.origin
    o_new = rays.opl[idx] + rays.n[idx] * best_t[idx]

    def end(mask: Bools, kind: Interaction, counter: str) -> None:
        if mask.any():
            out.count_for(counter, ray[mask])
            out.node(
                parent[mask], ray[mask], depth[mask], row.order, kind, hit_g[mask], d_g[mask], o_new[mask], amp[mask]
            )

    def go_on(
        mask: Bools, kind: Interaction, new_d: F64, opl: F64, new_amp: F64, n_next: float, next_step: int
    ) -> None:
        """Record the node; the ray goes on unless a limit ends it. ``new_d``, ``opl``, ``new_amp`` hold ``mask``."""
        if not mask.any():
            return
        ids = out.node(parent[mask], ray[mask], depth[mask], row.order, kind, hit_g[mask], new_d, opl, new_amp)
        deep = depth[mask] >= out.max_depth
        weak = ~deep & (new_amp * new_amp < out.min_power)
        out.count_for("depth_cut", ray[mask][deep])
        out.count_for("power_cut", ray[mask][weak])
        alive = ~(deep | weak)
        k = int(np.count_nonzero(alive))
        if k:
            out.next.append(
                _Rays(
                    ray=ray[mask][alive],
                    parent=ids[alive],
                    depth=depth[mask][alive],
                    p=hit_g[mask][alive],
                    d=new_d[alive],
                    opl=opl[alive],
                    amp=new_amp[alive],
                    last=np.full(k, row.order, dtype=np.int64),
                    travel=np.full(k, next_step, dtype=np.int64),
                    n=np.full(k, n_next),
                    section=np.full(k, row.section if n_next != 1.0 else -1, dtype=np.int64),
                )
            )

    mismatch = rays.n[idx] != n1
    end(mismatch, Interaction.MISMATCH, "medium_mismatch")
    live = ~mismatch
    if s.apertures:
        blocked = live & ~aperture_pass(s, hit[:, 0], hit[:, 1])
        end(blocked, Interaction.BLOCKED, "blocked")
        live &= ~blocked
    if not live.any():
        return

    if s.kind == "PARAXIAL":
        f = dict(s.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
        o_par = o_new - (hit[:, 0] ** 2 + hit[:, 1] ** 2) / (2.0 * f)
        new_d = deflect(s, hit[live], d_l[live], n1) @ rot.T
        go_on(live, Interaction.PARAXIAL, new_d, o_par[live], amp[live], n2, step)
        return
    if not s.is_mirror and n1 == n2 and row.split_r is None:
        go_on(live, Interaction.THROUGH, d_g[live], o_new[live], amp[live], n2, step)
        return

    nrm = np.full(d_l.shape, np.nan)
    nrm[live] = T._normals(grad[live])
    if s.is_mirror:
        new_d = np.full(d_l.shape, np.nan)
        new_d[live] = T._reflect(d_l[live], nrm[live])
        grazed = live & ~np.all(np.isfinite(new_d), axis=1)
        end(grazed, Interaction.GRAZED, "grazed")
        live &= ~grazed
        go_on(live, Interaction.MIRROR, new_d[live] @ rot.T, o_new[live], amp[live], n1, step)
        return

    new_d = np.full(d_l.shape, np.nan)
    tir = np.zeros(idx.size, dtype=bool)
    new_d[live], tir[live] = T._refract(d_l[live], nrm[live], n1, n2)
    grazed = live & ~np.all(np.isfinite(new_d), axis=1)  # a TIR row keeps its finite placeholder direction
    end(grazed, Interaction.GRAZED, "grazed")
    live &= ~grazed
    tir &= live
    if tir.any():
        out.count_for("tir", ray[tir])
        go_on(tir, Interaction.TIR, T._reflect(d_l[tir], nrm[tir]) @ rot.T, o_new[tir], amp[tir], n1, -step)
    passed = live & ~tir
    if row.split_r is None:
        go_on(passed, Interaction.REFRACT, new_d[passed] @ rot.T, o_new[passed], amp[passed], n2, step)
        return
    r = row.split_r
    transmitted = amp[passed] * math.sqrt(1.0 - r)
    go_on(passed, Interaction.SPLIT_T, new_d[passed] @ rot.T, o_new[passed], transmitted, n2, step)
    reflected = T._reflect(d_l[passed], nrm[passed]) @ rot.T
    go_on(passed, Interaction.SPLIT_R, reflected, o_new[passed], amp[passed] * math.sqrt(r), n1, -step)


@dataclass
class Chains:
    """Unbranched trees as (depth, ray) arrays; ``surface`` is -2 where a ray has no node at that depth."""

    surface: NDArray[np.int32]
    interaction: NDArray[np.int8]
    pos: F64
    dir: F64
    opl: F64


def chains(tree: RayTree, n_rays: int | None = None) -> Chains:
    """Per (depth, ray) view of a trace without splitters; raises ``ValueError`` for a branched tree."""
    n = int(tree.ray.max()) + 1 if n_rays is None else n_rays
    n_depth = int(tree.depth.max()) if tree.depth.size else 0
    surface = np.full((n_depth, n), -2, dtype=np.int32)
    interaction = np.zeros((n_depth, n), dtype=np.int8)
    pos = np.full((n_depth, n, 3), np.nan)
    dirs = np.full((n_depth, n, 3), np.nan)
    opl = np.full((n_depth, n), np.nan)
    row, col = tree.depth - 1, tree.ray
    if np.unique(row.astype(np.int64) * n + col).size != row.size:
        raise ValueError("the tree branches: chains needs one node per (depth, ray)")
    surface[row, col] = tree.surface
    interaction[row, col] = tree.interaction
    pos[row, col] = tree.pos
    dirs[row, col] = tree.dir
    opl[row, col] = tree.opl
    return Chains(surface, interaction, pos, dirs, opl)


def probe_crossing(probe: Probe, p: F64, d: F64, opl: F64, n: float) -> tuple[F64, F64, F64]:
    """Where lines (p, d) cross a probe, as ``trace``'s row there: ``(pos, opl, t)``. NaN where it lies behind."""
    p_l = (p - probe.origin) @ probe.rot
    d_l = d @ probe.rot
    hits = forward_hits(probe.surface, p_l, d_l, None, None, t_min=-T_EPS)
    t = hits.t[:, 0]
    return hits.hit[:, 0] @ probe.rot.T + probe.origin, opl + n * t, t
