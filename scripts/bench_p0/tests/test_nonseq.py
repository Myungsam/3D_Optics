"""Tests of proto/roots.py, proto/nonseq.py and the helpers of e6_nonseq.py (plan §3.1 lines 152-170, E6).

Run: ``uv run pytest scripts/bench_p0/tests/test_nonseq.py -n 1``.
"""

from __future__ import annotations

import dataclasses
import math

import common
import e6_nonseq
import numpy as np
import proto.nonseq as nonseq
import pytest
from proto.nonseq import (
    MAX_DEPTH,
    Interaction,
    build_table,
    chains,
    probe_crossing,
    surface_extents,
    trace_nonseq,
)
from proto.roots import (
    Extent,
    RootStats,
    SagBounds,
    _newton,
    brute_roots,
    forward_hits,
    forward_roots,
    sag_bounds,
)

from optray.contracts.optics_types import RayBundle, RayFailure
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface
from optray.glass.catalog import default_glass_provider
from optray.trace import tracer as T
from optray.zmx.load import load_zmx

GLASS = default_glass_provider()


def load(name: str):
    result = load_zmx(common.zmx_path(f"{name}.zmx"))
    assert result.ok, result.message
    return result.system


def table_of(name: str, wl: float | None = None):
    system = load(name)
    return system, build_table(system, system.wavelengths_um[system.primary_wl_index] if wl is None else wl, GLASS)


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def two_singlets(second_radius: float = 5.0):
    r2 = second_radius
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=2.0, glass_name="N-BK7", semi_diameter=5.0, semi_diameter_auto=False),
            make_surface(2, thickness=3.0, semi_diameter=5.0, semi_diameter_auto=False),
            make_surface(3, thickness=2.0, glass_name="F2", semi_diameter=r2, semi_diameter_auto=False),
            make_surface(4, thickness=10.0, semi_diameter=r2, semi_diameter_auto=False),
            make_surface(5),
        ],
        gcat=("SCHOTT",),
    )


def etalon(thickness: float = 5.0):
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=thickness, glass_name="N-BK7", semi_diameter=50.0, semi_diameter_auto=False),
            make_surface(2, thickness=10.0, semi_diameter=50.0, semi_diameter_auto=False),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )


# ---- forward_roots ------------------------------------------------------------


def on_surface_residual(surface, p, d, t) -> float:
    q = p + t[..., None] * d
    z = np.broadcast_to(T._sag_fn(surface.kind)(surface, q[..., 0], q[..., 1])[0], q[..., 0].shape)
    return float(np.max(np.abs(q[..., 2] - z)))


@pytest.mark.parametrize(
    ("name", "k", "start", "direction"),
    [
        ("LA1131", 1, (-20.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ("AL100200G", 1, (-60.0, 0.0, 2.0), (1.0, 0.0, 0.0)),
        ("AX2510-A", 2, (-20.0, 0.0, -0.5), (1.0, 0.0, 0.0)),
    ],
)
def test_a_chord_crosses_one_surface_at_two_distinct_roots(name, k, start, direction) -> None:
    """Plan line 168: distinct roots on LA1131, AL100200G and AX2510-A; ``_intersect`` cannot give the second one."""
    system, table = table_of(name)
    row = next(r for r in table.rows if r.surface.index == k)
    p, d = np.array([start]), unit([direction])
    t1, t2 = forward_roots(row.surface, p, d, row.extent, row.bounds)
    assert np.isfinite(t1[0]) and np.isfinite(t2[0])
    assert t2[0] - t1[0] > 1.0
    both = np.array([t1[0], t2[0]])[:, None]
    assert on_surface_residual(row.surface, p, d, both) < 1e-11
    reference = brute_roots(row.surface, p, d, row.extent, row.bounds)[0]
    assert reference.size == 2
    assert np.allclose(reference, both[:, 0], atol=1e-8, rtol=0.0)


def test_first_root_out_of_range_moves_to_the_second() -> None:
    """Plan line 168. On LA1131 S1 the first root of this chord lies at y = -25, outside the 12.7 mm range."""
    _, table = table_of("LA1131")
    row = table.rows[0]
    s = row.surface
    y_out, y_in = -25.0, 10.0
    z_out = float(T._sag_fn(s.kind)(s, np.array([0.0]), np.array([y_out]))[0][0])
    z_in = float(T._sag_fn(s.kind)(s, np.array([0.0]), np.array([y_in]))[0][0])
    d = unit([[0.0, y_in - y_out, z_in - z_out]])
    p = np.array([[0.0, y_out, z_out]]) - 5.0 * d
    expected = 5.0 + float(np.linalg.norm([y_in - y_out, z_in - z_out]))

    no_range = forward_hits(s, p, d, Extent("circ", 26.0, 26.0))
    assert no_range.t[0, 0] == pytest.approx(5.0, abs=1e-9)
    assert no_range.t[0, 1] == pytest.approx(expected, abs=1e-9)

    t1, t2 = forward_roots(s, p, d, row.extent, row.bounds)
    assert t1[0] == pytest.approx(expected, abs=1e-9)
    assert np.isnan(t2[0])


def test_a_start_on_the_surface_skips_its_own_root_and_returns_the_second() -> None:
    """``_intersect`` returns t ≈ 0 here, which is why it cannot serve (plan line 168)."""
    _, table = table_of("LA1131")
    row = table.rows[0]
    s = row.surface
    y0 = -10.0
    z0 = float(T._sag_fn(s.kind)(s, np.array([0.0]), np.array([y0]))[0][0])
    p, d = np.array([[0.0, y0, z0]]), unit([[0.0, 1.0, 0.0]])
    _, t_seq, _, fail = T._intersect(s, p, d)
    assert fail[0] == RayFailure.OK and abs(t_seq[0]) < 1e-9
    t1, t2 = forward_roots(s, p, d, row.extent, row.bounds)
    assert t1[0] == pytest.approx(20.0, abs=1e-9)
    assert np.isnan(t2[0])
    t1, _ = forward_roots(s, p, -d, row.extent, row.bounds)
    assert np.isnan(t1[0])  # the only other crossing of this line lies beyond the range


def test_no_root_is_nan() -> None:
    _, table = table_of("LA1131")
    row = table.rows[0]
    t1, t2 = forward_roots(row.surface, np.array([[0.0, 0.0, -5.0]]), unit([[0.0, 1.0, 0.0]]), row.extent, row.bounds)
    assert np.isnan(t1[0]) and np.isnan(t2[0])


@pytest.mark.parametrize(
    ("name", "k"), [("LA1131", 1), ("LA1131", 2), ("AL100200G", 1), ("AX2510-A", 2), ("45-940", 1)]
)
def test_first_root_is_bit_identical_to_intersect(name, k) -> None:
    """The Newton copy has to stay ``tracer._intersect``: same seed, same iterates, same bits."""
    _, table = table_of(name)
    row = next(r for r in table.rows if r.surface.index == k)
    s = row.surface
    rng = np.random.default_rng(3)
    n = 4000
    rho = row.extent.bound_radius * 0.95 * np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = rho * np.cos(phi) + row.extent.cx, rho * np.sin(phi) + row.extent.cy
    keep = row.extent.contains(x, y)
    x, y = x[keep], y[keep]
    d = unit(np.stack([rng.normal(0, 0.1, x.size), rng.normal(0, 0.1, x.size), np.ones(x.size)], axis=1))
    z = np.broadcast_to(T._sag_fn(s.kind)(s, x, y)[0], x.shape)
    p = np.stack([x, y, z], axis=1) - 7.0 * d
    hit_seq, t_seq, grad_seq, fail = T._intersect(s, p, d)
    hits = forward_hits(s, p, d, row.extent, row.bounds)
    ok = (fail == 0) & row.extent.contains(hit_seq[:, 0], hit_seq[:, 1])
    assert ok.sum() > 0.8 * x.size
    assert np.array_equal(hits.t[ok, 0], t_seq[ok])
    assert np.array_equal(hits.hit[ok, 0], hit_seq[ok])
    assert np.array_equal(hits.grad[ok, 0], grad_seq[ok])


def test_newton_copy_failure_modes() -> None:
    """A ray that never reaches the sphere does not converge; the copy says so instead of returning a point."""
    s = make_surface(1, curv=0.1)
    p, d = np.array([[0.0, 30.0, 0.0]]), np.array([[0.0, 0.0, 1.0]])
    t, _, _, ok = _newton(s, p, d, np.array([0.0]))
    assert not ok[0] and np.isnan(t[0])


def test_seed_filter_keeps_ordinary_rays_out_of_the_bracket_search() -> None:
    """F39: an ordinary ray must not reach the bracket search; AL75150G has real off-branch seeds (k = -0.675)."""
    rng = np.random.default_rng(1)
    for name in ("LA1131", "AL75150G", "AL100200G", "AX2510-A"):
        _, table = table_of(name)
        row = table.rows[0] if name != "AX2510-A" else table.rows[1]
        n = 2000
        rho = 0.95 * row.extent.bound_radius * np.sqrt(rng.uniform(0.0, 1.0, n))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        d = unit(np.stack([rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), np.ones(n)], axis=1))
        p = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.zeros(n)], axis=1) - 30.0 * d  # aims inside the range
        stats = RootStats()
        forward_hits(row.surface, p, d, row.extent, row.bounds, stats=stats)
        assert stats.rays == n
        assert stats.bracket_rays == 0, name


def test_a_chord_inside_one_part_needs_the_extremum_search() -> None:
    """F39: a chord of 0.116 mm on AX2510-A's cone lies inside one of the 64 parts. Under the plan's sign changes the
    vertex-plane seed still finds the second root, so the first root is the one lost. The extremum search finds both."""
    _, table = table_of("AX2510-A")
    row = table.rows[1]
    s = row.surface
    beta = 0.1763269807085
    assert s.kind == "ODDASPHE" and row.bounds.gmax == pytest.approx(beta * 1.05, rel=1e-9)
    y0, slope, chord = 2.0, 0.02, 0.116
    x = np.linspace(-1.0, 1.0, 2000001)  # z - sag along the line (x, y0, z0 + slope*x), with z0 left out
    g = slope * x + beta * np.hypot(x, y0)
    x_min = x[np.argmin(g)]
    curvature = beta * y0 * y0 / (x_min * x_min + y0 * y0) ** 1.5
    z0 = -float(g.min()) - 0.5 * curvature * (chord / 2.0) ** 2
    d = unit([[1.0, 0.0, slope]])
    p = np.array([[-20.0, y0, z0 - 20.0 * slope]])
    t1, t2 = forward_roots(s, p, d, row.extent, row.bounds, bins=65536, extremum=False)
    assert t2[0] - t1[0] == pytest.approx(chord, rel=0.01)
    stats = RootStats()
    t1_plan, t2_plan = forward_roots(s, p, d, row.extent, row.bounds, extremum=False, stats=stats)
    assert stats.bracket_rays == 1 and stats.bracket_roots == 0
    assert t1_plan[0] == pytest.approx(t2[0], abs=1e-9) and np.isnan(t2_plan[0])
    t1_own, t2_own = forward_roots(s, p, d, row.extent, row.bounds)
    assert t1_own[0] == pytest.approx(t1[0], abs=1e-9) and t2_own[0] == pytest.approx(t2[0], abs=1e-9)
    # one part is enough for a convex g, and a line that stays off the cone gets no false root
    assert forward_roots(s, p, d, row.extent, row.bounds, bins=1)[1][0] == pytest.approx(t2[0], abs=1e-9)
    t1_off, t2_off = forward_roots(s, p - np.array([[0.0, 0.0, 0.01]]), d, row.extent, row.bounds, bins=1)
    assert np.isfinite(t1_off[0]) and np.isfinite(t2_off[0])
    above = p + np.array([[0.0, 0.0, 1e-3]])
    assert np.isnan(forward_roots(s, above, d, row.extent, row.bounds)[1][0])


def test_the_extremum_search_finds_a_pair_on_a_curved_asphere() -> None:
    """AL100200G's polynomial alone has no quadric seed. A line just off a tangent holds a pair 0.1 mm apart, inside one
    of the 16 parts, and off the middle of the chord, where a node would sit on the extremum of a symmetric chord."""
    row = table_of("AL100200G")[1].rows[0]
    bare = dataclasses.replace(row.surface, curv=0.0, conic=0.0)
    bounds = sag_bounds(bare, row.extent)
    x0, y0 = 5.0, 20.0
    z0, gx, _ = T._sag_fn(bare.kind)(bare, np.array([x0]), np.array([y0]))
    d = unit([[1.0, 0.0, float(gx[0])]])
    p = np.array([[x0, y0, float(z0[0]) + 1e-7]]) - 75.0 * d
    reference = brute_roots(bare, p, d, row.extent, bounds, n_nodes=200001)[0]
    assert reference.size == 2 and 0.01 < reference[1] - reference[0] < 1.0
    t1, t2 = forward_roots(bare, p, d, row.extent, bounds)
    assert t1[0] == pytest.approx(reference[0], abs=1e-6)
    assert t2[0] == pytest.approx(reference[1], abs=1e-6)
    assert np.isnan(forward_roots(bare, p, d, row.extent, bounds, extremum=False)[1][0])  # sign changes lose the pair


@pytest.mark.parametrize(
    "surface",
    [
        make_surface(1, "TOROIDAL", curv=0.05, parm=((2, 1e-4),)),  # a y polynomial on a cylinder
        make_surface(1, "ODDASPHE", curv=0.02, conic=-0.5, parm=((1, -0.05), (3, 1e-4))),  # cone, curve and r³
        make_surface(1, "EVENASPH", curv=-0.03, conic=0.5, parm=((2, 2e-6), (4, -1e-9))),
        make_surface(1, "EVENASPH", parm=((1, 0.01), (2, 1e-5))),  # no quadric at all: only the plane seed
    ],
    ids=["toroidal_poly", "oddasphe_cone", "evenasph_concave", "evenasph_flat_base"],
)
def test_forward_roots_match_the_dense_reference_on_kinds_the_copies_lack(surface) -> None:
    """Surfaces of each non-exact kind beyond the three in ``tests/data/zmx``. Near-tangent rays stress the search."""
    extent = Extent("circ", 10.0, 10.0)
    row = dataclasses.make_dataclass("Row", ["surface", "extent", "bounds"])(
        surface, extent, sag_bounds(surface, extent)
    )
    survey = e6_nonseq.root_survey(row, np.random.default_rng(6), n_rays=400, n_nodes=8001)
    for family, entry in survey.items():
        assert entry["roots"] > 0 or family == "on_surface", family
        assert entry["missed_rate"] <= 0.01, (family, entry)
    # an extremum search that found a false root would show as a root the dense scan lacks far from any pair
    assert survey["axial"]["reference_blind"] == 0


def test_dense_reference_counts_each_root_once() -> None:
    """A node on the root gives a sign change on both sides of it: LA1131's flat S2 has one root, in the middle node."""
    _, table = table_of("LA1131")
    row = table.rows[1]
    assert row.surface.curv == 0.0
    p, d = np.array([[0.0, 0.0, -10.0]]), np.array([[0.0, 0.0, 1.0]])
    roots = brute_roots(row.surface, p, d, row.extent, row.bounds, n_nodes=5001)
    assert roots[0].size == 1
    assert roots[0][0] == pytest.approx(10.0, abs=1e-9)


def test_sag_bounds_hold_the_surface_and_the_slope() -> None:
    rng = np.random.default_rng(5)
    for name in ("LA1131", "AL100200G", "AX2510-A", "MPD124-M01", "45-089"):
        _, table = table_of(name)
        for row in table.rows:
            rho = row.extent.bound_radius * np.sqrt(rng.uniform(0.0, 1.0, 20000))
            phi = rng.uniform(0.0, 2.0 * np.pi, 20000)
            x, y = row.extent.cx + rho * np.cos(phi), row.extent.cy + rho * np.sin(phi)
            z, gx, gy = T._sag_fn(row.surface.kind)(row.surface, x, y)
            assert np.all(z >= row.bounds.zmin) and np.all(z <= row.bounds.zmax), name
            assert np.all(np.hypot(gx, gy) <= row.bounds.gmax), name


def test_extent_chord_matches_contains() -> None:
    rng = np.random.default_rng(7)
    for extent in (Extent("circ", 3.0, 3.0, 1.0, -2.0), Extent("rect", 3.0, 1.5, 0.5, 0.0), Extent("ellip", 3.0, 1.0)):
        p = rng.uniform(-10.0, 10.0, (500, 3))
        d = unit(rng.normal(size=(500, 3)))
        lo, hi = extent.chord(p, d)
        live = np.flatnonzero(hi > lo)
        assert live.size > 20
        for frac, inside in ((0.5, True), (-0.01, False), (1.01, False)):
            t = lo[live] + frac * (hi[live] - lo[live])
            q = p[live] + t[:, None] * d[live]
            assert np.all(extent.contains(q[:, 0], q[:, 1]) == inside)
        assert np.all(extent.contains(*(p[hi < lo] + 0.0 * d[hi < lo])[:, :2].T) == False)  # noqa: E712
    inside_axis = Extent("circ", 1.0, 1.0).chord(np.array([[0.5, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]))
    assert inside_axis[0][0] == -np.inf and inside_axis[1][0] == np.inf
    outside_axis = Extent("rect", 1.0, 1.0).chord(np.array([[5.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]))
    assert outside_axis[1][0] < outside_axis[0][0]


# ---- the table ----------------------------------------------------------------


def test_auto_diam_is_never_a_range() -> None:
    """F35, F11: image surfaces with a ray height for DIAM are probes; 22-155 S2 takes the section's explicit value."""
    system, table = table_of("22-155")
    by_index = {r.surface.index: r for r in table.rows}
    assert system.surfaces[2].semi_diameter_auto and not system.surfaces[2].apertures
    assert by_index[2].extent_rule == "section" and by_index[2].extent.a == 2.7
    assert [p.surface.index for p in table.probes] == [3]

    for name, image, height in (("LA1131", 3, 0.358), ("LA1116-AB", 3, 0.112), ("MPD124-M01", 4, 2e-14)):
        system, table = table_of(name)
        s = system.surfaces[image]
        assert s.semi_diameter_auto and s.semi_diameter == pytest.approx(height, rel=0.02)
        assert image in [p.surface.index for p in table.probes]
        assert image not in [r.surface.index for r in table.rows]

    # the same lens with a small auto DIAM on S2: still the section's range, not 1 mm
    s2 = dataclasses.replace(load("22-155").surfaces[2], semi_diameter=1.0)
    changed = dataclasses.replace(
        load("22-155"), surfaces=(*load("22-155").surfaces[:2], s2, load("22-155").surfaces[3])
    )
    assert surface_extents(changed, GLASS.indices(changed, 0.5876))[2][0].a == 2.7


def test_extent_rules_in_their_order() -> None:
    wl = 0.5876
    # explicit aperture beats a non-auto semi-diameter, centred on the aperture
    _, table = table_of("MPD124-M01")
    row = table.rows[0]
    assert row.surface.semi_diameter == pytest.approx(76.2) and not row.surface.semi_diameter_auto
    assert (row.extent_rule, row.extent.a, row.extent.cy) == ("aperture", 12.7, pytest.approx(35.92102448428))
    # rectangle stays a rectangle
    _, table = table_of("45-940")
    assert (table.rows[0].extent.kind, table.rows[0].extent.a, table.rows[0].extent.b) == ("rect", 5.0, 1.5)
    # non-auto semi-diameter
    _, table = table_of("plate")
    assert (table.rows[0].extent_rule, table.rows[0].extent.a) == ("semi_diameter", 25.0)
    # a stop: its range is the part's disc, its hole blocks
    _, table = table_of("landscape")
    assert (table.rows[0].extent_rule, table.rows[0].extent.a) == ("part_disc", 12.7)
    # nothing at all: 3w, recomputed from the pilot, and an error without one
    bare = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.01, thickness=2.0, glass_name="N-BK7", semi_diameter=4.0),
            make_surface(2, thickness=5.0, semi_diameter=3.0),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )
    with pytest.raises(ValueError, match="3w"):
        build_table(bare, wl, GLASS)
    table = build_table(bare, wl, GLASS, pilot_w_mm=1.5)
    assert [(r.extent_rule, r.extent.a) for r in table.rows] == [("3w", 4.5), ("3w", 4.5)]
    assert build_table(bare, wl, GLASS, pilot_w_mm=2.0).rows[0].extent.a == 6.0


def test_coordbrk_is_not_in_the_table_and_air_dummies_are_probes() -> None:
    _, table = table_of("mirror_fold")
    assert [r.surface.index for r in table.rows] == [3]
    assert [p.surface.index for p in table.probes] == [1, 5]
    assert [s[0] for s in table.sequence] == [1, 3, 5]
    assert all(r.surface.kind != "COORDBRK" for r in table.rows)


def test_glass_sections() -> None:
    _, table = table_of("45-089")
    assert [r.section for r in table.rows] == [0, 0, 0]
    assert len(table.sections) == 1
    table = build_table(two_singlets(), 0.5876, GLASS)
    assert [r.section for r in table.rows] == [0, 0, 1, 1]
    _, table = table_of("MPD124-M01")
    assert [r.section for r in table.rows] == [-1]
    for center, radius in build_table(two_singlets(), 0.5876, GLASS).sections.values():
        assert radius > 5.0 and np.isfinite(center).all()


def test_media_sides_follow_the_chief_ray_through_a_mirror() -> None:
    """After a mirror the chief ray arrives along local -z (plan line 161)."""
    s = [
        make_surface(0, thickness=math.inf),
        make_surface(1, thickness=20.0, is_mirror=True, semi_diameter=9.0, semi_diameter_auto=False),
        make_surface(2, thickness=-3.0, glass_name="N-BK7", semi_diameter=9.0, semi_diameter_auto=False),
        make_surface(3, thickness=-10.0, semi_diameter=9.0, semi_diameter_auto=False),
        make_surface(4),
    ]
    # a mirror with thickness 20 means going on along +z: the fold is carried by negative DISZ, so flip it
    s[1] = dataclasses.replace(s[1], thickness=-20.0)
    table = build_table(build_system(s, gcat=("SCHOTT",)), 0.5876, GLASS)
    signs = {r.surface.index: r.chief_sign for r in table.rows}
    assert signs == {1: 1.0, 2: -1.0, 3: -1.0}


# ---- the tracer against trace ---------------------------------------------------


@pytest.mark.parametrize("name", ["LA1131", "45-089", "AL100200G", "AX2510-A", "MPD124-M01", "mirror_fold", "PS810-A"])
def test_sequentially_equivalent_rays_agree_with_trace(name) -> None:
    system = load(name)
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, GLASS)
    pos, dirs, _ = e6_nonseq.launch_rays(system, table, np.random.default_rng(2), scale=0.05)
    case = e6_nonseq.compare(system, table, pos, dirs, GLASS)
    assert case["eligible"] > 100
    assert case["pos_max"] <= 1e-9
    assert case["dir_max"] <= 1e-12
    assert case["opl_max"] <= 1e-9
    assert case["rim_absorbed"] == 0
    assert case["medium_mismatch"] == 0
    assert case["order_diverged"] == 0


def test_bounding_spheres_only_save_work(monkeypatch) -> None:
    """Plan line 164: the sphere prefilter removes candidates and never a hit, on rays of every kind."""
    for name in ("LA1131", "45-089", "MPD124-M01", "plate_coordbrk20", "45-940", "AX2510-A"):
        system, table = table_of(name)
        pos, dirs, _ = e6_nonseq.launch_rays(system, table, np.random.default_rng(4), scale=0.05)
        filtered = trace_nonseq(table, pos, dirs)
        with monkeypatch.context() as patch:
            patch.setattr(nonseq, "_candidates", lambda row, p, d: np.arange(p.shape[0]))
            everything = trace_nonseq(table, pos, dirs)
        assert filtered.stats.rays < everything.stats.rays, name
        for field in ("ray", "depth", "surface", "interaction", "pos", "dir", "opl", "rim_absorbed", "medium_mismatch"):
            assert np.array_equal(getattr(filtered, field), getattr(everything, field), equal_nan=True), (name, field)


def test_probe_crossing_reads_traces_row() -> None:
    system, table = table_of("LA1131")
    d = unit([[0.0, 0.01, 1.0]])
    p = np.array([[0.0, 1.0, -30.0]])
    seq = T.trace(system, RayBundle(p, d, table.wl_um), GLASS)
    tree = trace_nonseq(table, p, d)
    chain = chains(tree, 1)
    pos, opl, t = probe_crossing(table.probes[0], chain.pos[1], chain.dir[1], chain.opl[1], table.probes[0].n_before)
    assert t[0] == pytest.approx(44.2049, abs=0.1)
    assert np.linalg.norm(pos - seq.pos[3]) < 1e-11
    assert abs(opl[0] - seq.opl[3, 0]) < 1e-11


def test_paraxial_focuses_at_plus_f_and_agrees_with_trace() -> None:
    """The preamble's sign test, for a ray tracer: f = 100 mm focuses at +100 mm, and the OPL is ``trace``'s."""
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 100.0, 100.0, aperture_radius_mm=20.0),
            make_surface(2),
        ]
    )
    table = build_table(system, 0.55, GLASS)
    y = np.linspace(-15.0, 15.0, 31)
    p = np.stack([np.zeros(31), y, np.full(31, -10.0)], axis=1)
    d = np.tile([0.0, 0.0, 1.0], (31, 1))
    seq = T.trace(system, RayBundle(p, d, 0.55), GLASS)
    tree = trace_nonseq(table, p, d)
    chain = chains(tree, 31)
    assert (chain.interaction[0] == Interaction.PARAXIAL).all()
    assert np.array_equal(chain.dir[0], seq.dir[1])
    assert np.array_equal(chain.opl[0], seq.opl[1])
    at_focus, _, t = probe_crossing(table.probes[0], chain.pos[0], chain.dir[0], chain.opl[0], 1.0)
    assert np.max(np.abs(at_focus[:, 1])) < 1e-9
    assert np.all(t > 0.0)


def test_the_gap_on_the_far_ray_comes_from_trace_and_both_tracers_share_a_larger_error() -> None:
    """Plan line 410 wants a cause per file. From the tree's own last segment only the last step's rounding shows: that
    says which tracer the gap comes from. How far both are from the truth takes a trace from the launch. That number,
    from p0-v-nonseq check 03, shows in f64 too: a plate in air must keep the input direction, and what it loses over
    the path to the plane is the size of the shared error."""
    name = e6_nonseq.VERIFIED_FAR_RAY["file"]
    system = e6_nonseq.load_system(name)
    table = build_table(system, system.wavelengths_um[system.primary_wl_index], GLASS)
    pos, dirs, _ = e6_nonseq.launch_rays(system, table, np.random.default_rng(e6_nonseq.seed_of(name)))
    case = e6_nonseq.compare(system, table, pos, dirs, GLASS)
    assert case["surfaces"]["pos_max"] < 1e-12  # the real surfaces are not where the gap comes from
    ray = case["worst"]["pos"]["ray"]
    assert ray == e6_nonseq.VERIFIED_FAR_RAY["ray"]
    assert case["pos_max"] == pytest.approx(e6_nonseq.VERIFIED_FAR_RAY["gap_mm"], rel=0.05)
    cause = e6_nonseq.cause_of(system, table, pos, dirs, GLASS, case["worst"]["pos"])
    segment = cause["same_last_segment"]
    assert cause["surface"] == 5 and segment["t_mm"] > 1e4
    assert segment["trace_pos_err_mm"] == pytest.approx(case["pos_max"], rel=0.05)
    assert segment["nonseq_pos_err_mm"] < 1e-2 * segment["trace_pos_err_mm"]
    exit_dir = chains(trace_nonseq(table, pos[[ray]], dirs[[ray]]), 1).dir[1, 0]
    shared = abs(exit_dir[2] - dirs[ray, 2]) / abs(dirs[ray, 2]) * segment["t_mm"]
    assert shared == pytest.approx(e6_nonseq.VERIFIED_FAR_RAY["nonseq_pos_err_mm"], rel=0.1)


def test_cause_reads_a_probe_before_the_first_real_surface() -> None:
    """PS810-A's S1 dummy comes first: its crossing starts at the launch, not at the last surface of the table."""
    system, table = table_of("PS810-A")
    p, d = np.array([[0.0, 1.0, -20.0]]), unit([[0.0, 0.01, 1.0]])
    exact = e6_nonseq.cause_of(system, table, p, d, GLASS, {"ray": 0, "surface": 1, "value": 0.0})["same_last_segment"]
    assert exact["t_mm"] == pytest.approx(20.0 / d[0, 2], rel=1e-12)
    assert exact["trace_pos_err_mm"] < 1e-12 and exact["nonseq_pos_err_mm"] < 1e-12


def test_near_parallel_trend_agrees_with_the_gap_the_verifier_measured_from_the_launch() -> None:
    trend = e6_nonseq.near_parallel_trend(GLASS)
    assert all(row["valid"] for row in trend)
    gaps = [row["gap_pos_mm"] for row in trend]
    assert gaps[-1] > 1e3 * gaps[3] > 0.0
    for row, verified in zip(trend, e6_nonseq.VERIFIED_TREND, strict=True):
        assert row["elevation_rad"] == verified["elevation_rad"]
        if verified["gap_mm"] >= 1e-10:  # below this it is a few ulps
            assert row["gap_pos_mm"] == pytest.approx(verified["gap_mm"], rel=0.5)


def far_ray_through_the_plate(table):
    """A ray 1e-5 rad off the image plane of plate_coordbrk20: its crossing lies about 2.3 km past the plate."""
    elevation = 1e-5
    d = np.array([[0.0, -math.cos(elevation), math.sin(elevation)]])
    return -e6_nonseq.LAUNCH_MM * d, d


def test_gate_a_judges_by_the_smallest_cos_i_up_to_each_row() -> None:
    """A real surface before the ray turns grazing stays judged, on the same ray whose far plane gate A drops."""
    system, table = table_of("plate_coordbrk20")
    p, d = far_ray_through_the_plate(table)
    clean = e6_nonseq.compare(system, table, p, d, GLASS)
    assert clean["comparisons"] == 3 and clean["a"]["dropped"] == 1
    assert clean["a"]["pos_max"] <= 1e-9 < clean["a"]["dropped_pos_max"]
    assert clean["a"]["dropped_pos_max"] == clean["pos_max"]
    assert clean["cos_i_min"] < 1e-4
    row = table.rows[1]
    shifted = dataclasses.replace(row, origin=row.origin + np.array([0.0, 0.0, 1e-8]))
    planted = dataclasses.replace(table, rows=(table.rows[0], shifted))
    defect = e6_nonseq.compare(system, planted, p, d, GLASS, filter_table=table)
    assert defect["a"]["dropped"] == 1 and defect["a"]["pos_max"] > 1e-9

    seq = T.trace(system, RayBundle(p, d, table.wl_um), GLASS)
    cos = e6_nonseq._row_cos(system, seq)
    assert set(cos) == {s.index for s in system.surfaces[1:]}  # the COORDBRK rows count too
    assert cos[4][0] < 1e-4 and cos[3][0] > 0.1


def test_gate_a_is_read_from_trace_so_the_tree_cannot_move_a_comparison_out() -> None:
    system, table = table_of("LA1131")
    p, d = np.array([[0.0, 1.0, -20.0]]), unit([[0.0, 0.01, 1.0]])
    image = table.probes[-1]
    moved = dataclasses.replace(image, origin=image.origin + np.array([0.0, 0.0, 5000.0]))
    planted = e6_nonseq.compare(system, dataclasses.replace(table, probes=(moved,)), p, d, GLASS, filter_table=table)
    assert planted["a"]["dropped"] == 0 and planted["a"]["pos_max"] > 1000.0


def test_the_point_family_stays_off_the_edge_of_the_range() -> None:
    """p0-v-nonseq check 15: exactly on the edge a ray's route hangs on the last bit."""
    system, table = table_of("LA1131")
    pos, dirs, family = e6_nonseq.launch_rays(system, table, np.random.default_rng(1), scale=0.05)
    seq = T.trace(system, RayBundle(pos, dirs, table.wl_um), GLASS)
    radius = np.hypot(seq.pos[1, family == 2, 0], seq.pos[1, family == 2, 1])
    assert 12.7 * (1.0 - 2e-9) < np.nanmax(radius) < 12.7 * (1.0 - 5e-10)


def test_the_cap_removes_a_far_plane_and_keeps_the_uncapped_value_beside_it() -> None:
    name = "plate_coordbrk20.zmx"
    system = e6_nonseq.load_system(name)
    table = build_table(system, system.wavelengths_um[system.primary_wl_index], GLASS)
    pos, dirs, _ = e6_nonseq.launch_rays(system, table, np.random.default_rng(e6_nonseq.seed_of(name)))
    case = e6_nonseq.compare(system, table, pos, dirs, GLASS)
    capped = case["capped"]
    assert case["pos_max"] > 1e-9 >= capped["pos_max"]
    assert capped["opl_max"] <= 1e-9 and capped["dir_max"] <= 1e-12
    assert capped["rays_removed"] >= 1
    assert set(capped["removed_by_surface"]) == {"S5"}  # the image plane; S2 and S3 are real and always compared
    removed = capped["removed_by_surface"]["S5"]
    assert removed["rays"] == capped["rays_removed"]
    assert removed["crossing_max_mm"] > e6_nonseq.CROSSING_CAP_MM
    assert removed["pos_max_mm"] == case["pos_max"]  # the far crossing is the one that carried the value
    assert capped["pos_max"] >= case["surfaces"]["pos_max"]


def test_the_cap_never_removes_a_real_surface_of_that_ray() -> None:
    """A defect on a real surface shows even on a ray whose image-plane crossing the cap removes."""
    system, table = table_of("plate_coordbrk20")
    p, d = far_ray_through_the_plate(table)
    clean = e6_nonseq.compare(system, table, p, d, GLASS)
    assert clean["eligible"] == 1 and clean["capped"]["rays_removed"] == 1
    assert clean["pos_max"] > 1e-7 > 1e-9 > clean["capped"]["pos_max"]  # trace's far step, removed by the cap
    row = table.rows[1]
    shifted = dataclasses.replace(row, origin=row.origin + np.array([0.0, 0.0, 1e-8]))
    planted = dataclasses.replace(table, rows=(table.rows[0], shifted))
    defect = e6_nonseq.compare(system, planted, p, d, GLASS, filter_table=table)
    assert defect["capped"]["rays_removed"] == 1
    assert defect["capped"]["pos_max"] > 1e-9


def test_the_cap_is_inclusive_and_read_from_trace(monkeypatch) -> None:
    """A crossing exactly at the cap is compared, one ulp nearer cap removes it. ``trace`` sets the distance: the tree's
    own crossing, planted far away here, cannot move a plane out of the comparison."""
    system, table = table_of("LA1131")
    p, d = np.array([[0.0, 1.0, -20.0]]), unit([[0.0, 0.01, 1.0]])
    seq = T.trace(system, RayBundle(p, d, table.wl_um), GLASS)
    distance = abs(float(np.sum((seq.pos[3, 0] - seq.pos[2, 0]) * seq.dir[2, 0])))
    monkeypatch.setattr(e6_nonseq, "CROSSING_CAP_MM", distance)
    assert e6_nonseq.compare(system, table, p, d, GLASS)["capped"]["rays_removed"] == 0
    monkeypatch.setattr(e6_nonseq, "CROSSING_CAP_MM", math.nextafter(distance, 0.0))
    assert e6_nonseq.compare(system, table, p, d, GLASS)["capped"]["rays_removed"] == 1

    monkeypatch.setattr(e6_nonseq, "CROSSING_CAP_MM", 1000.0)
    image = table.probes[-1]
    moved = dataclasses.replace(image, origin=image.origin + np.array([0.0, 0.0, 5000.0]))
    planted = e6_nonseq.compare(system, dataclasses.replace(table, probes=(moved,)), p, d, GLASS, filter_table=table)
    assert planted["capped"]["rays_removed"] == 0
    assert planted["capped"]["pos_max"] > 1000.0


def test_negative_controls_of_e6_catch_planted_defects() -> None:
    """Every planted defect must move its estimator past the limit (preamble rule 5)."""
    for control in e6_nonseq.planted_defects(GLASS, scale=0.02):
        assert control["ok"], control


# ---- rim and medium counters: the positive tests of plan line 163 -------------------


def test_la1131_side_exit_is_rim_absorbed() -> None:
    system, table = table_of("LA1131")
    tree = e6_nonseq.la1131_side_exit(table)
    assert tree.rim_absorbed.tolist() == [1]
    assert tree.medium_mismatch.tolist() == [0]
    assert tree.exited.tolist() == [0]
    end = tree.interaction == Interaction.RIM
    assert end.sum() == 1
    center, radius = table.sections[0]
    assert np.linalg.norm(tree.pos[end][0] - center) == pytest.approx(radius, rel=1e-9)
    assert tree.surface[end][0] == -1
    assert tree.opl[end][0] > tree.opl[~end][0]


def test_ps810a_back_face_out_of_range_is_rim_absorbed() -> None:
    """The wedge's tilted back face reaches past the range: exactly the rays ``trace`` vignettes at S3."""
    system, table = table_of("PS810-A")
    pos, dirs = e6_nonseq.ps810a_rays()
    tree = trace_nonseq(table, pos, dirs)
    seq = T.trace(system, RayBundle(pos, dirs, table.wl_um), GLASS)
    vignetted_at_back = (seq.fail_reason == RayFailure.VIGNETTED) & (seq.fail_surface == 3)
    assert vignetted_at_back.sum() > 0
    assert np.array_equal(tree.rim_absorbed > 0, vignetted_at_back)
    assert tree.medium_mismatch.sum() == 0


def test_biconcave_side_entry_is_medium_mismatch_and_legal_reentry_is_not() -> None:
    table = build_table(e6_nonseq.biconcave_lens(), 0.5876, GLASS)
    tree = e6_nonseq.biconcave_side_entry(table)
    assert tree.medium_mismatch.tolist() == [1]
    assert tree.rim_absorbed.tolist() == [0]
    assert (tree.interaction == Interaction.MISMATCH).sum() == 1

    # legal: a ray in the air behind the concave S2 meets the rising surface from its air side. Its dz is positive and
    # it still crosses from +z to -z, so the side must come from the surface normal and not from the sign of dz.
    p = np.array([[0.0, 0.0, 2.2]])
    d = unit([[0.0, 1.0, 0.2]])
    tree = trace_nonseq(table, p, d)
    assert tree.medium_mismatch.tolist() == [0]
    assert tree.interaction[0] == Interaction.REFRACT
    assert tree.surface[0] == 1


def test_a_ray_from_the_side_of_a_plano_convex_lens() -> None:
    """Plan line 168: a ray entering through the side, which is not modelled, meets S1 from its glass side."""
    _, table = table_of("LA1131")
    d = unit([[0.0, -1.0, -0.3]])  # crosses the side at z = 4, behind the rim of S1 (3.35), and sinks through S1
    start = np.array([[0.0, 12.7, 4.0]]) - 40.0 * d
    tree = trace_nonseq(table, start, d)
    assert tree.medium_mismatch.tolist() == [1]
    assert tree.surface[0] == 0 and tree.interaction[0] == Interaction.MISMATCH
    assert abs(tree.pos[0, 1]) < 12.7

    # the same lens entered from the air side of S1 is ordinary
    entry = trace_nonseq(table, np.array([[0.0, 12.0, -5.0]]), unit([[0.0, 0.0, 1.0]]))
    assert entry.medium_mismatch.tolist() == [0] and entry.interaction[0] == Interaction.REFRACT


def test_next_hit_in_another_glass_section_is_rim_absorbed() -> None:
    """Leaves the first plate through its side; the next surface in range belongs to the second plate."""
    table = build_table(two_singlets(second_radius=20.0), 0.5876, GLASS)
    start_in_glass = dataclasses.replace(table, n_start=table.rows[0].n_after)
    tree = trace_nonseq(start_in_glass, np.array([[0.0, 4.5, 1.0]]), unit([[0.0, 1.0, 1.0]]))
    assert tree.rim_absorbed.tolist() == [1]
    assert tree.interaction.tolist() == [Interaction.RIM]
    assert tree.medium_mismatch.tolist() == [0]


def test_tir_reflects_where_trace_fails() -> None:
    system, table = table_of("LA1131")
    n = table.rows[0].n_after
    # inside the glass toward the flat back face, beyond the critical angle
    angle = math.asin(1.0 / n) + 0.1
    d = unit([[0.0, math.sin(angle), math.cos(angle)]])
    p = np.array([[0.0, 0.0, 4.0]])
    tree = trace_nonseq(dataclasses.replace(table, n_start=n), p, d, max_depth=2)
    assert tree.interaction[0] == Interaction.TIR and tree.surface[0] == 1
    assert tree.tir.tolist() == [1]
    assert tree.dir[0, 2] == pytest.approx(-d[0, 2], abs=1e-15)
    start = np.array([[0.0, 0.0, 4.0]])
    glass_system = dataclasses.replace(
        system, surfaces=(dataclasses.replace(system.surfaces[0], glass_name="N-BK7"), *system.surfaces[1:])
    )
    seq = T.trace(glass_system, RayBundle(start, d, table.wl_um), GLASS, start_surface=2)
    assert seq.fail_reason[0] == RayFailure.TIR


def test_tir_on_one_surface_hits_that_surface_again() -> None:
    """Plan line 168: same-surface TIR. A ray whispering inside LA1131's S1 sphere meets S1 again at the next root."""
    _, table = table_of("LA1131")
    s = table.rows[0].surface
    n = table.rows[0].n_after
    y0 = 2.0
    z0 = float(T._sag_fn(s.kind)(s, np.array([0.0]), np.array([y0]))[0][0])
    # just below the surface, almost along it: beyond the critical angle at both crossings
    start = np.array([[0.0, y0, z0 + 1e-3]])
    r = 1.0 / s.curv
    tangent = unit([[0.0, r - z0, y0]])
    d = unit(tangent + np.array([[0.0, 0.0, -0.08]]))
    tree = trace_nonseq(dataclasses.replace(table, n_start=n), start, d, max_depth=4)
    first_two = tree.surface[:2]
    assert first_two.tolist() == [0, 0]
    assert tree.interaction[0] == Interaction.TIR and tree.interaction[1] == Interaction.TIR
    assert tree.pos[1, 1] > tree.pos[0, 1]


# ---- nearest-surface rule ---------------------------------------------------------


def zero_gap():
    """Air | N-BK7 | F2 | air with an N-BK7 layer of zero thickness: a root at |t| ≤ T_EPS on the next surface."""
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=0.0, glass_name="N-BK7", semi_diameter=5.0, semi_diameter_auto=False),
            make_surface(2, thickness=5.0, glass_name="F2", semi_diameter=5.0, semi_diameter_auto=False),
            make_surface(3, thickness=20.0, semi_diameter=5.0, semi_diameter_auto=False),
            make_surface(4),
        ],
        gcat=("SCHOTT",),
    )


def test_zero_thickness_takes_the_next_surface_in_part_order() -> None:
    system = zero_gap()
    table = build_table(system, 0.5876, GLASS)
    p = np.array([[0.0, 1.0, -5.0]])
    d = unit([[0.0, 0.1, 1.0]])
    tree = trace_nonseq(table, p, d)
    assert tree.surface.tolist() == [0, 1, 2]
    assert tree.medium_mismatch.sum() == 0 and tree.rim_absorbed.sum() == 0
    assert tree.pos[0, 2] == tree.pos[1, 2] == 0.0
    seq = T.trace(system, RayBundle(p, d, 0.5876), GLASS)
    chain = chains(tree, 1)
    for depth, k in enumerate((1, 2, 3)):
        assert np.linalg.norm(chain.pos[depth] - seq.pos[k]) < 1e-12
        assert np.linalg.norm(chain.dir[depth] - seq.dir[k]) < 1e-15
        assert abs(chain.opl[depth, 0] - seq.opl[k, 0]) < 1e-12


def test_zero_thickness_in_reverse_takes_the_previous_surface() -> None:
    table = build_table(zero_gap(), 0.5876, GLASS)
    p = np.array([[0.0, 1.0, 30.0]])
    d = unit([[0.0, 0.1, -1.0]])
    tree = trace_nonseq(table, p, d)
    assert tree.surface.tolist() == [2, 1, 0]
    assert tree.medium_mismatch.sum() == 0


def test_a_launch_has_hit_nothing_so_t_eps_excludes_no_surface() -> None:
    """Plan line 164: T_EPS applies to the surface just hit. ``aim_chief_ray`` starts on the SURF 1 vertex plane."""
    table = build_table(etalon(), 0.5876, GLASS)
    d = np.array([[0.0, 0.0, 1.0]])
    for z in (-1e-8, 0.0, 1e-8):
        tree = trace_nonseq(table, np.array([[0.0, 0.0, z]]), d)
        assert tree.surface.tolist() == [0, 1] and tree.medium_mismatch.tolist() == [0], z
    # behind S1 by more than T_EPS: inside the glass with an air ray, which meets S2 from the wrong side
    tree = trace_nonseq(table, np.array([[0.0, 0.0, 1e-3]]), d)
    assert tree.surface.tolist() == [1] and tree.medium_mismatch.tolist() == [1]

    system, la1131 = table_of("LA1131")
    start = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    tilt = np.tile([0.0, 0.0, 1.0], (2, 1))
    seq = T.trace(system, RayBundle(start, tilt, la1131.wl_um), GLASS)
    chain = chains(trace_nonseq(la1131, start, tilt), 2)
    assert np.array_equal(chain.pos[0], seq.pos[1])
    assert np.array_equal(chain.opl[1], seq.opl[2])


# ---- the ray tree -------------------------------------------------------------------


def test_power_limit_ends_a_splitting_tree() -> None:
    table = build_table(etalon(), 0.5876, GLASS, split_r={1: 0.5, 2: 0.5})
    tree = trace_nonseq(table, np.array([[0.0, 0.0, -5.0]]), np.array([[0.0, 0.0, 1.0]]))
    assert tree.power_cut.sum() > 0 and tree.depth_cut.sum() == 0
    powers = tree.amp**2
    children = tree.parent >= 0
    assert np.all(powers[children] <= powers[tree.parent[children]] + 1e-15)
    assert np.all(tree.depth[children] == tree.depth[tree.parent[children]] + 1)
    assert tree.depth.max() <= 21
    # energy: what left plus what the limit cut equals the launch
    has_child = np.zeros(tree.parent.size, dtype=bool)
    has_child[tree.parent[children]] = True
    cut = powers[~has_child & (powers < 1e-6)].sum()
    assert tree.exit_power[0] + cut == pytest.approx(1.0, abs=1e-5)


def test_depth_limit_ends_a_bouncing_ray() -> None:
    table = build_table(etalon(), 0.5876, GLASS, split_r={1: 0.99, 2: 0.99})
    tree = trace_nonseq(table, np.array([[0.0, 0.0, -5.0]]), np.array([[0.0, 0.0, 1.0]]), min_power=0.0)
    assert tree.depth.max() == MAX_DEPTH
    assert tree.depth_cut.sum() > 0


def test_tir_waveguide_ends_at_the_rim() -> None:
    """A plate is a waveguide: TIR between its faces until the ray leaves the range, then rim_absorbed once."""
    n = build_table(etalon(thickness=1.0), 0.5876, GLASS).rows[0].n_after
    table = dataclasses.replace(build_table(etalon(thickness=1.0), 0.5876, GLASS), n_start=n)
    angle = math.asin(1.0 / n) + 0.3
    d = unit([[0.0, math.sin(angle), math.cos(angle)]])
    tree = trace_nonseq(table, np.array([[0.0, 0.0, 0.5]]), d)
    assert tree.rim_absorbed.tolist() == [1]
    assert tree.tir[0] >= 20
    assert tree.depth_cut.sum() == 0
    assert np.all(np.diff(tree.opl) > 0.0)


def test_chains_refuses_a_branched_tree() -> None:
    table = build_table(etalon(), 0.5876, GLASS, split_r={1: 0.5, 2: 0.5})
    tree = trace_nonseq(table, np.array([[0.0, 0.0, -5.0]]), np.array([[0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match="branches"):
        chains(tree)


def test_light_reverses_through_a_lens() -> None:
    """Independent of ``trace``: reversing the output of LA1131 and of 45-089 retraces the input ray."""
    rng = np.random.default_rng(9)
    for name in ("LA1131", "45-089", "AL100200G"):
        _, table = table_of(name)
        n = 500
        reach = table.rows[0].extent.a * 0.7
        rho = reach * np.sqrt(rng.uniform(0.0, 1.0, n))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        d = unit(np.stack([rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), np.ones(n)], axis=1))
        p = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.full(n, -10.0)], axis=1)
        forward = chains(trace_nonseq(table, p, d), n)
        last = len(table.rows) - 1
        through = forward.surface[last] == last  # the others left the range on the way
        assert through.sum() > 0.8 * n
        back_start = forward.pos[last, through] + 50.0 * forward.dir[last, through]
        back = chains(trace_nonseq(table, back_start, -forward.dir[last, through]))
        assert (back.surface[last] == 0).all()
        assert np.max(np.linalg.norm(back.dir[last] + d[through], axis=1)) < 1e-12
        assert np.max(np.linalg.norm(back.pos[last] - forward.pos[0, through], axis=1)) < 1e-10
        forward_path = forward.opl[last, through] - forward.opl[0, through]
        assert np.max(np.abs(back.opl[last] - 50.0 - forward_path)) < 1e-10


# ---- rules of plan line 158 -----------------------------------------------------------


def test_22_155_beam_wider_than_the_range_loses_no_power() -> None:
    """Plan line 158: rays outside 2.7 mm pass beside the lens, the others go through; nothing is absorbed."""
    table = build_table(load("22-155"), 0.5876, GLASS)
    tree = e6_nonseq.wide_beam_22_155(table)
    assert tree.rim_absorbed.sum() == 0 and tree.medium_mismatch.sum() == 0 and tree.blocked.sum() == 0
    assert tree.exit_power.sum() == pytest.approx(tree.exit_power.size, rel=1e-12)
    assert 0 < np.count_nonzero(np.isin(np.arange(tree.exit_power.size), tree.ray)) < tree.exit_power.size


def test_a_stop_blocks_outside_its_hole_inside_the_part_only() -> None:
    table = build_table(load("landscape"), 0.5876, GLASS)
    p = np.array([[0.0, 2.0, -5.0], [0.0, 5.0, -5.0], [0.0, 20.0, -5.0]])
    d = np.tile([0.0, 0.0, 1.0], (3, 1))
    tree = trace_nonseq(table, p, d)
    assert tree.blocked.tolist() == [0, 1, 0]
    assert tree.exited.tolist() == [1, 0, 1]
    assert (tree.ray == 2).sum() == 0  # beyond the part's disc: no interaction at all


def test_a_surface_with_a_hole_blocks_inside_the_range() -> None:
    annulus = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                thickness=5.0,
                glass_name="N-BK7",
                semi_diameter=10.0,
                semi_diameter_auto=False,
                apertures=(Aperture("circ", 2.0, 10.0, 10.0, 0.0, 0.0, False),),
            ),
            make_surface(2, thickness=5.0, semi_diameter=10.0, semi_diameter_auto=False),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )
    table = build_table(annulus, 0.5876, GLASS)
    p = np.array([[0.0, 1.0, -5.0], [0.0, 5.0, -5.0], [0.0, 11.0, -5.0]])
    tree = trace_nonseq(table, p, np.tile([0.0, 0.0, 1.0], (3, 1)))
    assert tree.blocked.tolist() == [1, 0, 0]
    assert tree.exited.tolist() == [0, 1, 1]


def test_e6_runs_end_to_end_and_an_official_run_keeps_the_accuracy_result(monkeypatch, tmp_path) -> None:
    """The quick run writes a whole result; a timing run replaces the timing only (lead's drain, plan line 416)."""
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path / "ckpt"))
    e6_nonseq.main()
    first = common.read_result("E6")
    assert len(first["params"]["files"]) == e6_nonseq.EXPECTED_FILES
    assert {f["file"] for f in first["params"]["files"]} == set(e6_nonseq.loadable_files()[0])
    assert all(c["ok"] for c in first["negative_controls"])
    assert first["verdict"] in ("합격", "복구")
    assert (tmp_path / "E6.detail.json").is_file()
    for row in first["params"]["files"]:
        assert row["speed"]["nonseq_rays_per_s_equivalent"] > 0.0
        assert {"pos_max_mm", "dir_max", "opl_max_mm", "rim_absorbed", "medium_mismatch"} <= set(row)
        assert {"capped_pos_max_mm", "capped_dir_max", "capped_opl_max_mm", "cap_rays_removed"} <= set(row)
        assert {"comparisons", "a_pos_max_mm", "a_dir_max", "a_opl_max_mm", "a_dropped"} <= set(row)
        assert "missed_root_rate_worst" in row
    assert "ac25.crossing_cap_mm" not in first["proposals"]
    assert first["proposals"]["ac25.min_cos_i"] == e6_nonseq.MIN_COS_I
    assert first["proposals"]["ac25.ceiling_pos_mm"] == e6_nonseq.RECOVERY_MAX_MM
    assert "ac25.option_b_max_pos_mm" in first["proposals"]
    assert {f"{quantity}, {e6_nonseq.GATE_A}" for quantity in ("위치 오차", "방향 오차", "OPL 오차")} <= {
        c["name"] for c in first["criteria"]
    }
    gates = first["params"]["gates"]
    assert gates["comparisons"] == sum(row["comparisons"] for row in first["params"]["files"]) > 0
    assert gates["retired_crossing_cap"]["cap_mm"] == e6_nonseq.CROSSING_CAP_MM
    assert any("plan 168" in note and "%" in note for note in first["notes_ko"])
    assert any("forward_hits_fixed" in note and "check 04" in note for note in first["notes_ko"])
    assert any("tracer.py:193-196" in note and "check 12" in note for note in first["notes_ko"])

    monkeypatch.setattr(e6_nonseq, "_timing_only", lambda: True)
    e6_nonseq.main()
    second = common.read_result("E6")
    assert second["criteria"] == first["criteria"]
    assert second["negative_controls"] == first["negative_controls"]
    assert second["timing"] != first["timing"]


def test_sag_bounds_of_a_surface_without_finite_samples_are_open() -> None:
    bounds = sag_bounds(make_surface(1, curv=1.0), Extent("circ", 5.0, 5.0, 100.0, 0.0))
    assert bounds == SagBounds(-math.inf, math.inf, math.inf)
