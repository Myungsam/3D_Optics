"""Pipeline cache costs (W6 perf-cache, wave/pipeline.py): in-glass sections, frozen replay plans, kept per-call work.

Each cost change keeps the result bit for bit, except the in-glass sections: they changed method (a2 to the gap's
entry plane + a pop4 hop instead of an a2 trace to every plane), and their bounds against the former a2-to-the-plane
section are pinned here (wave/pipeline.py, "In-glass sections")."""

import dataclasses
import math
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource
from optray.contracts.wave_types import Field, GridSpec, Medium, pilot_from_waist
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.glass.catalog import default_glass_provider
from optray.wave import pipeline as pl
from optray.wave.propagators.pop4 import Pop4, debye_estimate_rad
from optray.wave.surface_op import inverse_aim

DATA = Path(__file__).resolve().parents[2] / "data"
GRID = GridSpec(n=128, preview_n=64, n_max=512)  # small grids keep the unit tests fast
WL_UM = 0.6328
with (DATA / "ac_constants.toml").open("rb") as _fh:
    AC18 = tomllib.load(_fh)["ac18"]
# In-glass hop vs the former a2-to-the-plane section on the AC-18 beam (w0 = 1 mm, waist s = −50, [ac18].n, no
# promotion): (complex rel L2, intensity rel L2) bounds, numerics-only (no AC key). Measured 2026-10-23: LA1131
# 4.1e-4 / 6.6e-6, AL100200G 1.6e-3 / 3.1e-5, 45-089 2.7e-2 / 6.8e-3 (w0 overfills its r = 1.25 mm). The gap is the
# diffraction the geometric a2 map leaves out (a2 with rays at every pixel agrees with 128² rays to 1e-8 on LA1131).
# 45-089's apertures clip 4.5 % of that beam: its in-glass sections carry the edge warning (EDGE_CLIP_WARN_REL; user
# decision 2026-10-23), since the clip edge's diffraction is under-sampled (1.2e-2 grid dependence, 512² vs 1024²).
IN_GLASS_BOUND = {"LA1131": (1e-3, 2e-5), "AL100200G": (3e-3, 1e-4), "45-089": (4e-2, 1.2e-2)}
HOP_POWER_REL = 1e-6  # the hop is free propagation in one medium: it keeps the entry's power
HOP_GRID_REL = 5e-5  # LA1131 hop at 512² vs 1024² (measured 1.0e-5; its distance to a2 is 4e-4 on both)


@pytest.fixture(scope="module")
def glass():
    return default_glass_provider()


def _load(part):
    result = pl._resolve("load_zmx")(DATA / "zmx" / f"{part}.zmx")
    assert result.ok, result.message
    return result.system


@pytest.fixture(scope="module")
def la1131():
    return _load("LA1131")


def _plane_coords(plane):
    ny, nx = plane.shape
    return (np.arange(nx) - nx // 2)[None, :] * plane.dx_mm, (np.arange(ny) - ny // 2)[:, None] * plane.dy_mm


def _tem00_input(plane, w, waist_s, wl_um=WL_UM):
    x, y = _plane_coords(plane)
    pilot = pilot_from_waist((w, w), (waist_s, waist_s), plane.s_mm, plane.n, wl_um, plane.frame)
    q_inv = 1.0 / complex(pilot.Q[0, 0])
    u = np.exp(-0.5j * pilot.k0_per_mm * (x * x + y * y) * q_inv).astype(np.complex64)
    return Field(u, plane.dx_mm, plane.dy_mm, wl_um, plane.n, plane.s_mm, "plane", None, None, plane.frame), pilot


def _tilted(field, sin_x):
    x, _ = _plane_coords(pl._plane_of(field))
    u = (field.u * np.exp(-1j * field.k0_per_mm * field.n * sin_x * x)).astype(np.complex64)
    return dataclasses.replace(field, u=u)


def _c1(system, glass, source, w=1.0, waist_s=-10.0, model="ray"):
    """C1 build with a TEM00 input on the source plane (replayable), and that input."""
    given = _tem00_input(pl.WavePipeline(system, glass, source, GRID, model).input_plane(), w, waist_s, source.wl_um)
    return pl.WavePipeline(system, glass, source, GRID, model, input_field=given).build_cache(), given[0]


def _paraxial(f_mm, length_mm):
    return build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, f_mm, length_mm), make_surface(2)],
        wavelengths_um=(WL_UM,),
    )


@pytest.fixture(scope="module")
def replay_cases(glass, la1131):
    """(cache, own input): LA1131 a2 element (C1 laser), an f = 100 PARAXIAL lens into its focus (C1 laser), and
    LA1131 by a1 (glass gap as a pop4 segment) under a plane wave."""
    laser = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    cases = [_c1(la1131, glass, laser), _c1(_paraxial(100.0, 150.0), glass, laser)]
    plane_wave = pl.WavePipeline(la1131, glass, PlaneWaveSource(WL_UM, 4.0), GRID, "thin").build_cache()
    cases.append((plane_wave, plane_wave.chain[0].start[0]))
    return cases


def _segments(cache):
    return [p for p in cache._pieces if isinstance(p, pl._Segment) and isinstance(p.prop, Pop4) and p.length > 0.0]


def _rerun(seg, anchor, ds):
    """The frozen prop the former ``_Segment.frozen`` made: the anchor call re-run with ``record``."""
    prop = seg.prop
    if prop.debye_rad is None:
        est = debye_estimate_rad(anchor[0], anchor[1], ds)
        prop = dataclasses.replace(prop, debye_rad=0.0 if est is None else est)
    record = []
    dataclasses.replace(prop, record=record)(anchor[0], anchor[1], ds, seg.medium)
    return dataclasses.replace(prop, plan=tuple(record))


def _same_frozen(a, b):
    return (a.plan, a.debye_rad, a.theta_max_rad, a.handoff) == (b.plan, b.debye_rad, b.theta_max_rad, b.handoff)


# --- frozen plans recorded as the calls run (prof-mask "plan recording", prof-led C3) ---------------------------------


def test_the_build_freezes_each_segment_call_as_a_rerun_would(replay_cases):
    """The build keeps every segment call's frozen prop (Debye criterion, leg plan) as it runs; it equals what
    re-running that call with ``record`` gives, and ``frozen`` hands it out without another call."""
    checked = 0
    for cache, _ in replay_cases:
        for seg in _segments(cache):
            key = (id(seg.start[0]), seg.length)
            kept = seg.plans[key]
            assert _same_frozen(kept, _rerun(seg, seg.start, seg.length)), (seg.lo, seg.hi)
            assert seg.frozen(seg.start, seg.length) is kept
            if seg.waist_call_d is not None:
                waist = seg.plans[(id(seg.start[0]), seg.waist_call_d)]
                assert _same_frozen(waist, _rerun(seg, seg.start, seg.waist_call_d))
            checked += 1
    assert checked >= 4


def test_an_at_query_freezes_its_call_so_the_replay_runs_each_segment_once(replay_cases, monkeypatch):
    """A replay to a plane inside a segment takes the plan of the ``at()`` call for that plane (the replay's own
    ``at(s)``): every pop4 call of the replay runs a bound plan (no recording run), and its own input lands on at(s)
    bit for bit."""
    cache, own = replay_cases[1]  # PARAXIAL f = 100: source segment, lens, segment into the focus
    calls = []
    real = Pop4.__call__

    def counting(self, *args, **kw):
        calls.append(self.plan is not None)
        return real(self, *args, **kw)

    monkeypatch.setattr(Pop4, "__call__", counting)
    for s in (50.0, 99.0, 120.0):
        ref = cache.at(s)
        calls.clear()
        out = cache.replay(_tilted(own, 1e-5), s)
        assert all(calls) and 2 <= len(calls) <= 3, (s, calls)  # source segment, (whole segment,) the call to s
        np.testing.assert_array_equal(cache.replay(own, s).u, ref.u)
        assert out.u.shape == ref.u.shape


def test_frozen_queries_are_bounded(replay_cases):
    cache, _ = replay_cases[1]
    seg = _segments(cache)[-1]
    for k in range(pl.FROZEN_QUERIES + 10):
        cache.at(seg.lo + (k + 1) * (seg.hi - seg.lo) / (pl.FROZEN_QUERIES + 20))
    assert len(seg.queried) == pl.FROZEN_QUERIES
    assert len(seg.anchors) <= pl.FROZEN_QUERIES


def test_waist_anchor_is_decided_once_per_plane(replay_cases, monkeypatch):
    """I5 R3d: the waist-anchor decision (``_route`` + ``_legs``: FFTs) is kept per path offset."""
    cache, _ = replay_cases[1]
    seg = next(p for p in _segments(cache) if p.waist is not None)
    d = seg.waist_d - 0.01 * seg.length  # nearer the waist: the leg check runs
    routes = []
    real = Pop4._route

    def counting(self, *args, **kw):
        routes.append(1)
        return real(self, *args, **kw)

    monkeypatch.setattr(Pop4, "_route", counting)
    first = seg.waist_anchor(d)
    assert routes == [1]
    assert seg.waist_anchor(d) is first and routes == [1]
    assert seg._waist_anchor(d) == first


def _routed_waist_anchor(seg, d):
    """``_Segment._waist_anchor``'s leg check run in full (``_route`` + ``_legs``), for a plane nearer the waist."""
    prop, (f0, p0) = seg.prop, seg.start
    _, _, route, cur = prop._route(f0, p0, d - seg.origin_d)
    legs = prop._legs(route, cur, p0)
    if [kind for kind, _, _ in legs] != ["concentric"]:
        return True
    cut = prop.handoff[0] if prop.handoff else None
    return cut is not None and min(legs[0][1], legs[0][2]) < cut < max(legs[0][1], legs[0][2])


def test_a_plane_across_the_start_pilots_waist_plane_takes_the_waist_anchor_without_routing(
    replay_cases, la1131, glass, monkeypatch
):
    """Drain #6: a span from the start across its pilot's waist plane never routes as one concentric leg, so a plane
    nearer the waist whose span crosses that plane takes the waist anchor with no ``_route`` (an FFT and a
    re-reference per new plane: most planes of the appended segment); the other planes keep the leg check. The answer
    is the full check's on both sides of the waist (a focusing paraxial lens; LA1131's appended segment)."""
    from optray.wave.pilot import waist_plane_s_mm

    source = LaserSource(WL_UM, (1.0, 1.0), -50.0, (1.0, 1.0))
    image = pl.WavePipeline(la1131, glass, source, GRID).build_cache().s_range()[1]
    ext = pl.WavePipeline(la1131, glass, source, GRID, s_end_mm=image + 15.0).build_cache()
    segs = [next(p for p in _segments(replay_cases[1][0]) if p.waist is not None), ext._pieces[-1]]
    assert segs[1].branch and segs[1].waist is not None
    routes = []
    real = Pop4._route

    def counting(self, *args, **kw):
        routes.append(1)
        return real(self, *args, **kw)

    crossed = 0
    for seg in segs:
        p0 = seg.start[1]
        w = waist_plane_s_mm(p0) - p0.s_mm
        half = 0.5 * abs(seg.waist_d - seg.origin_d)
        for d in np.linspace(seg.waist_d - 0.9 * half, min(seg.length, seg.waist_d + 0.9 * half), 9):
            if not abs(d - seg.waist_d) < abs(d - seg.origin_d):
                continue
            across = min(0.0, d - seg.origin_d) < w < max(0.0, d - seg.origin_d)
            monkeypatch.setattr(Pop4, "_route", counting)
            routes.clear()
            got = seg._waist_anchor(float(d))
            monkeypatch.setattr(Pop4, "_route", real)
            assert routes == ([] if across else [1]), (seg.lo, d)
            assert got == _routed_waist_anchor(seg, float(d)), (seg.lo, d)
            crossed += across
    assert crossed >= 6


# --- per-replay work kept (prof-mask cause 2) --------------------------------------------------------------------------


def _gaussian(n, dx, w):
    x = (np.arange(n) - n // 2) * dx
    u = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w**2).astype(np.complex64)
    return Field(u, dx, dx, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)


def test_operator_input_rereference_is_computed_once_per_grid(monkeypatch):
    """``_OpStep.prepare`` keeps the re-reference factor of the last input grid and reference (the same on every
    replay of the frozen chain); the prepared field is the one ``_as_sphere_quad`` gives, bit for bit."""
    ref_q = np.eye(2, dtype=np.complex128) * complex(50.0, 400.0)
    step = pl._OpStep(0.0, None, ref_q, (64, 64), 0, None)
    made = []
    real = pl._sphere_quad_factor

    def counting(field, q):
        made.append(field.u.shape)
        return real(field, q)

    monkeypatch.setattr(pl, "_sphere_quad_factor", counting)
    a, b = _gaussian(64, 0.01, 0.1), _gaussian(64, 0.01, 0.2)
    for field in (a, b, a):
        np.testing.assert_array_equal(step.prepare(field, []).u, pl._as_sphere_quad(field, ref_q, real(field, ref_q)).u)
    assert made == [(64, 64)]
    step.prepare(_gaussian(64, 0.02, 0.1), [])  # another pitch: a new factor
    assert len(made) == 2


def _tilt_reference(field):
    """The former ``_tilt_note``: complex128 power spectrum centroid."""
    spec = np.abs(np.fft.fft2(np.asarray(field.u, np.complex128))) ** 2
    total = float(spec.sum())
    if total <= 0.0:
        return []
    ny, nx = field.u.shape
    steps = (
        abs(float((spec.sum(axis=0) * np.fft.fftfreq(nx)).sum()) / total),
        abs(float((spec.sum(axis=1) * np.fft.fftfreq(ny)).sum()) / total),
    )
    step = 2.0 * math.pi * max(steps)
    if step > pl.NYQUIST_GRADIENT_LIMIT:
        return [("nyquist", f"replay 입력 기울기: 위상 {step:.2f} rad/px > π/2 (고정 격자)")]
    return []


def test_tilt_note_screen_gives_the_complex128_note_exactly():
    """The complex64 screen decides only far from the limit; every note (and no note) equals the complex128 one,
    tilts swept across the limit and around the screen's margin."""
    base = _gaussian(128, 0.01, 0.2)
    x = (np.arange(128) - 64)[None, :]
    limit = pl.NYQUIST_GRADIENT_LIMIT
    phis = [0.0, 0.5 * limit, 2.0 * limit, limit - 2 * pl.TILT_SCREEN_RAD, limit + 2 * pl.TILT_SCREEN_RAD]
    phis += list(limit + np.linspace(-1.5, 1.5, 31) * pl.TILT_SCREEN_RAD)
    hits = 0
    for phi in phis:
        field = dataclasses.replace(base, u=(base.u * np.exp(1j * phi * x)).astype(np.complex64))
        notes = []
        pl._tilt_note(field, notes)
        assert notes == _tilt_reference(field), phi
        hits += bool(notes)
    assert 0 < hits < len(phis)
    zero, notes = dataclasses.replace(base, u=np.zeros_like(base.u)), []
    pl._tilt_note(zero, notes)
    assert notes == []


def test_power_is_kept_per_field_object():
    field = _gaussian(64, 0.01, 0.1)
    p = pl._power(field)
    assert p == float(np.sum(np.abs(field.u) ** 2, dtype=np.float64)) * field.dx * field.dy
    assert pl._POWERS[field] == p and pl._power(field) == p


# --- in-glass sections -------------------------------------------------------------------------------------------------


def _interior(cache):
    return next(p for p in cache._pieces if isinstance(p, pl._Interior))


def test_in_glass_plane_is_the_entry_plane_plus_one_pop4_hop(la1131, glass):
    """An interior plane = the a2 element to its gap's entry plane (S1, out_s at its label) and one pop4 call in the
    glass over the path to it, θ_max bound to the entry's a2 value; the surface plane itself is the entry."""
    for preview in (True, False):
        build = pl._Build(
            pl.WavePipeline(la1131, glass, LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0)), GRID), None, preview
        )
        cache = build.run()
        piece = _interior(cache)
        entry = piece.build(build.labels[1])(*piece.start)
        np.testing.assert_array_equal(cache.at(build.labels[1]).u, entry.field.u)
        hop = dataclasses.replace(build.pop4, theta_max_rad=float(entry.diagnostics["theta_max_rad"]))
        medium = Medium(float(build.media[1]), "N-BK7")
        for s in (0.5, 2.67, 5.0):
            out = hop(entry.field, entry.pilot, s - build.labels[1], medium)
            got = cache.at(s)
            np.testing.assert_array_equal(got.u, out.field.u)
            assert (got.dx, got.dy, got.representation, got.ref_R, got.frame) == (
                out.field.dx,
                out.field.dy,
                out.field.representation,
                out.field.ref_R,
                out.field.frame,
            )
            assert got.s_mm == s and got.n == pytest.approx(medium.n)
            assert pl._power(got) == pytest.approx(pl._power(entry.field), rel=HOP_POWER_REL)


def test_each_glass_gap_takes_its_own_entry_once_even_from_two_threads(glass, monkeypatch):
    """45-089 (cemented): a plane in the second glass takes the entry on S2's plane; each entry operator is built
    once per gap, also when two threads ask for planes of the same gap together."""
    system = _load("45-089")
    calls = []
    real = inverse_aim.build_operator

    def spy(system_, glass_, chief, first, wl, **kw):
        calls.append(kw["out_s_mm"])
        return real(system_, glass_, chief, first, wl, **kw)

    monkeypatch.setattr(inverse_aim, "build_operator", spy)
    cache = pl.WavePipeline(system, glass, LaserSource(0.5876, (0.5, 0.5), -10.0, (1.0, 1.0)), GRID).build_cache(
        preview=True
    )
    built = len(calls)
    piece = _interior(cache)
    assert [a for a, _ in piece.gaps] == pytest.approx([0.0, 1.97])
    threads = [threading.Thread(target=cache.at, args=(s,)) for s in (2.2, 2.5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cache.at(1.0)
    cache.at(2.9)
    assert sorted(calls[built:]) == pytest.approx([0.0, 1.97])
    assert cache.at(2.5).n == pytest.approx(piece.gaps[1][1].n) and piece.gaps[1][1].n != pytest.approx(
        piece.gaps[0][1].n
    )


def test_in_glass_replay_runs_the_kept_entry_map_and_the_frozen_hop(la1131, glass, monkeypatch):
    """A replay to an interior plane: the source segment, the gap's replay operator (its map traced once, on the
    gap's first replay, then kept), the hop on the plan of that plane's at() call; its own input gives at(s) bit for
    bit."""
    cache, own = _c1(la1131, glass, LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0)))
    traced = []
    real_map = inverse_aim.InverseAimOperator._map

    def counting_map(self, *args, **kw):
        traced.append(1)
        return real_map(self, *args, **kw)

    pops = []
    real_pop = Pop4.__call__

    def counting_pop(self, *args, **kw):
        pops.append(self.plan is not None)
        return real_pop(self, *args, **kw)

    for s, maps in ((2.67, [1]), (4.0, [])):
        ref = cache.at(s)
        monkeypatch.setattr(inverse_aim.InverseAimOperator, "_map", counting_map)
        monkeypatch.setattr(Pop4, "__call__", counting_pop)
        out = cache.replay(_tilted(own, 1e-5), s)
        assert traced == maps and pops == [True, True], (s, traced, pops)
        np.testing.assert_array_equal(cache.replay(own, s).u, ref.u)
        assert (out.dx, out.u.shape) == (ref.dx, ref.u.shape)
        monkeypatch.undo()
        pops.clear()
        traced.clear()


def test_entry_operators_and_their_maps_are_not_kept_by_sections_and_replays_rebuild_them_bit_identically(glass):
    """I6 R1 M4: the in-glass entry planes keep only their results; sections (warm included) hold no a2 map. A replay
    makes the gap's operator again and traces the build's map: own input = at(s) and a tilted input gives the same
    field before and after the operator is dropped and made again (a third operator, fresh map)."""
    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, auto_promote=False)
    plane = pl.WavePipeline(system, glass, source, grid).input_plane()
    given = _tem00_input(plane, 1.0, -50.0, source.wl_um)
    cache = pl.WavePipeline(system, glass, source, grid, input_field=given).build_cache()
    cache.warm_interiors()
    piece = _interior(cache)
    for s in (1.0, 2.5):
        cache.at(s)
    assert piece.replay_ops == {} and all(len(v) == 2 for v in piece.entries.values())
    tilted = _tilted(given[0], 1e-4)
    first = {s: (cache.replay(given[0], s).u.copy(), cache.replay(tilted, s).u.copy()) for s in (1.0, 2.5)}
    assert sorted(piece.replay_ops) == [0, 1]
    piece.replay_ops.clear()  # drop the replay operators and their maps: the next replay traces afresh
    for s, (own_u, tilted_u) in first.items():
        np.testing.assert_array_equal(own_u, cache.at(s).u)
        np.testing.assert_array_equal(cache.replay(given[0], s).u, own_u)
        np.testing.assert_array_equal(cache.replay(tilted, s).u, tilted_u)


def _on_grid(a, b):
    """``b`` sampled on ``a``'s grid (cubic on its residual) and put on ``a``'s reference."""
    x, y = np.broadcast_arrays(*pl._coords(a.u.shape, a.dx, a.dy))
    nyb, nxb = b.u.shape
    at = [y / b.dy + nyb // 2, x / b.dx + nxb // 2]
    ub = np.asarray(b.u, np.complex128)
    u = ndimage.map_coordinates(ub.real, at, order=3) + 1j * ndimage.map_coordinates(ub.imag, at, order=3)
    return u * np.exp(1j * (pl._ref_phase(b, x, y) - pl._ref_phase(a, x, y)))


@pytest.mark.parametrize("part", AC18["parts"])
def test_in_glass_sections_stay_within_the_pinned_bounds_of_the_a2_path(glass, part):
    """The AC-18 beam at [ac18].n (no promotion): every in-glass section against the former a2 trace to the same plane
    within ``IN_GLASS_BOUND`` (complex and intensity rel L2), the hop keeps the entry's power, and the sections warn
    the same kinds as the a2 path did, plus the one aperture-edge warning where the element clips (45-089 only)."""
    system = _load(part)
    source = LaserSource(system.wavelengths_um[0], (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=int(AC18["n"]), preview_n=256, auto_promote=False)
    cache = pl.WavePipeline(system, glass, source, grid, "ray").build_cache()
    piece = _interior(cache)
    tol, tol_i = IN_GLASS_BOUND[part]
    ends = [a for a, _ in piece.gaps] + [piece.a2_s(piece.hi)]
    for i in range(len(piece.gaps)):
        for frac in (0.5, 0.999):
            t = ends[i] + frac * (ends[i + 1] - ends[i])
            s = piece.lo + t - piece.a2_s(piece.lo)  # an on-axis element: labels are paths
            former = piece.build(piece.a2_s(s))(*piece.start)
            new = cache.at(s)
            a = np.asarray(former.field.u, np.complex128)
            b = _on_grid(former.field, new)
            assert np.linalg.norm(b - a) / np.linalg.norm(a) <= tol, s
            ia, ib = np.abs(a) ** 2, np.abs(b) ** 2
            assert np.linalg.norm(ib - ia) / np.linalg.norm(ia) <= tol_i, s
            assert pl._power(new) == pytest.approx(pl._power(piece.entry(i)[0].field), rel=HOP_POWER_REL)
            edge = [w for w in cache.warnings_at(s) if "구경 가장자리 회절" in w[1]]
            assert len(edge) == (1 if part == "45-089" else 0), (s, edge)
            kinds = {code for code, _ in set(cache.warnings_at(s)) - set(edge)} - {code for code, _ in piece.prior}
            assert kinds == {code for code, _ in former.warnings}, s


# --- contract v1.12: per-query cancel ----------------------------------------------------------------------------------


class _Token:
    def __init__(self, cancelled):
        self.cancelled = cancelled

    def is_cancelled(self):
        return self.cancelled


class _CountingToken:
    """Set from its ``at``-th poll on (None: never)."""

    def __init__(self, at=None):
        self.at, self.polls = at, 0

    def is_cancelled(self):
        self.polls += 1
        return self.at is not None and self.polls >= self.at


def test_a_query_token_stops_an_in_glass_query_at_its_next_poll_and_stores_nothing(glass):
    """W7 L3: ``at``/``warnings_at(s, cancel=token)`` evaluate a plane outside the LRU inside ``wave.cancel.scope``:
    the first query of an unwarmed glass gap (entry a2 operator + hop) stops at the poll where the token is set,
    raising CancelledError, and stores no entry and no LRU plane; a later query equals a fresh cache's. A never-set
    token gives the token-free result bit for bit, and a kept plane is served whatever the token."""
    from concurrent.futures import CancelledError

    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, auto_promote=False)

    def build():
        return pl.WavePipeline(system, glass, source, grid).build_cache()

    fresh = build()
    want = {s: (np.asarray(fresh.at(s).u).copy(), fresh.warnings_at(s)) for s in (1.0, 2.5, 30.0)}
    full = _CountingToken()
    probe = build()
    probe.at(1.0, cancel=full)  # the polls of one unwarmed in-glass query
    np.testing.assert_array_equal(probe.at(1.0).u, want[1.0][0])
    assert full.polls > 5
    entry = _CountingToken()
    unwarmed = _interior(build())  # built outside the scope: a token-free build polls an enclosing token (R2-L2)
    with pl.wcancel.scope(entry):
        unwarmed.entry(0)  # the polls of the entry alone: the hop's come after it
    assert 2 < entry.polls < full.polls
    for k in (1, entry.polls // 2, entry.polls, full.polls):
        for query in ("at", "warnings_at"):
            cache = build()
            with pytest.raises(CancelledError):
                getattr(cache, query)(1.0, cancel=_CountingToken(k))
            piece = _interior(cache)
            assert 1.0 not in cache._lru and cache._running == {}, (k, query)
            assert piece.entries == ({} if k <= entry.polls else piece.entries), (k, query)  # whole entries only
            if k > entry.polls:  # stopped in the hop: the entry made before it is a whole, valid one
                np.testing.assert_array_equal(piece.entries[0][0].field.u, _interior(fresh).entry(0)[0].field.u)
            np.testing.assert_array_equal(cache.at(1.0).u, want[1.0][0])
    cache = build()
    for s, (u, warned) in want.items():
        np.testing.assert_array_equal(cache.at(s, cancel=_CountingToken()).u, u)
        assert cache.warnings_at(s, cancel=_CountingToken()) == warned
        np.testing.assert_array_equal(cache.at(s, cancel=_Token(True)).u, u)  # kept in the LRU: served


def test_a_token_free_query_keeps_an_enclosing_scope_token(glass):
    """W7 round 2 R2-L2: ``at(s)`` without ``cancel`` evaluates under the caller's own ``wave.cancel.scope`` (it does
    not clear it): inside a scope whose token is set, an uncached plane stops at its first poll (CancelledError)
    and stores nothing; outside it, the same plane gives the plain result."""
    from concurrent.futures import CancelledError

    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, auto_promote=False)
    cache, fresh = (pl.WavePipeline(system, glass, source, grid).build_cache() for _ in range(2))
    for s in (1.0, 30.0):  # an in-glass plane and a free-segment plane, both uncached
        with pl.wcancel.scope(_Token(True)), pytest.raises(CancelledError):
            cache.at(s)
        assert s not in cache._lru and cache._running == {}, s
        with pl.wcancel.scope(_Token(False)):
            inside = np.asarray(cache.at(s).u).copy()
        np.testing.assert_array_equal(inside, fresh.at(s).u)


def test_a_token_free_build_keeps_an_enclosing_scope_token(glass):
    """W7 round 2 (R2-L2 follow-up): ``build_cache()`` without ``cancel`` builds under the caller's own
    ``wave.cancel.scope``: inside a scope whose token is set it stops at the first poll (CancelledError); under an
    unset outer token the cache equals a plain build's bit for bit."""
    from concurrent.futures import CancelledError

    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    pipe = pl.WavePipeline(system, glass, source, GridSpec(n=128, preview_n=64, auto_promote=False))
    with pl.wcancel.scope(_Token(True)), pytest.raises(CancelledError):
        pipe.build_cache()
    with pl.wcancel.scope(_Token(False)):
        inside = pipe.build_cache()
    plain = pipe.build_cache()
    assert inside.s_range() == plain.s_range()
    for s in (-20.0, 1.0, 5.0, 30.0):
        np.testing.assert_array_equal(inside.at(s).u, plain.at(s).u, err_msg=f"s = {s}")
        assert inside.warnings_at(s) == plain.warnings_at(s), s


def test_a_token_free_warm_keeps_an_enclosing_scope_token(glass):
    """W7 round 2 (R2-L2 follow-up): ``warm_interiors()`` without ``cancel``, run in the calling thread (budget 1),
    makes each entry under the caller's own ``wave.cancel.scope``: inside a scope whose token is set every entry
    stops at its first poll and nothing is stored (``_warm`` leaves a stopped entry to the query); under an unset
    outer token every entry is made, equal to a fresh cache's bit for bit."""
    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    pipe = pl.WavePipeline(system, glass, source, GridSpec(n=128, preview_n=64, auto_promote=False))
    cache, fresh = pipe.build_cache(), pipe.build_cache()
    piece = _interior(cache)
    with pl.wfft.fft_threads_scope(1):
        with pl.wcancel.scope(_Token(True)):
            cache.warm_interiors()
        assert piece.entries == {}
        with pl.wcancel.scope(_Token(False)):
            cache.warm_interiors()
    assert sorted(piece.entries) == list(range(len(piece.gaps)))
    for i, (res, _) in piece.entries.items():
        np.testing.assert_array_equal(res.field.u, _interior(fresh).entry(i)[0].field.u)


def test_a_waiter_with_a_set_token_stops_waiting_for_another_threads_evaluation(glass, monkeypatch):
    """W7 L3: a second query of a plane another thread is evaluating waits for it, but leaves once its own token is
    set (CancelledError), while the evaluation completes for the first caller."""
    from concurrent.futures import CancelledError

    cache = pl.WavePipeline(
        _load("LA1131"), glass, LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0)), GRID
    ).build_cache(preview=True)
    release, real = threading.Event(), pl.PipelineCache._evaluate

    def slow(self, s):
        release.wait(5.0)
        return real(self, s)

    monkeypatch.setattr(pl.PipelineCache, "_evaluate", slow)
    got = []
    first = threading.Thread(target=lambda: got.append(cache.at(31.0)))
    first.start()
    deadline = time.monotonic() + 5.0
    while 31.0 not in cache._running and time.monotonic() < deadline:
        time.sleep(0.005)
    t0 = time.monotonic()
    with pytest.raises(CancelledError):
        cache.at(31.0, cancel=_Token(True))
    assert time.monotonic() - t0 < 2.0 and not release.is_set()
    release.set()
    first.join(10.0)
    assert len(got) == 1 and 31.0 in cache._lru


# --- replay memo (keyword extension for GsmCache, perf-sources) --------------------------------------------------------


@pytest.fixture(scope="module")
def memo_cases(glass, la1131):
    """(cache, own input, planes): LA1131 a2 element (object side, glass, image side, past focus), the routed LA1131
    w = 5 build whose image-side segment runs a caustic Debye leg, and an f = 100 PARAXIAL focus (waist anchor)."""
    laser = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    cases = [(*_c1(la1131, glass, laser), (-5.0, 0.0, 1.0, 2.67, 4.0, 5.34, 30.0, 46.0, 60.0))]
    source, grid = LaserSource(WL_UM, (5.0, 5.0), 0.0, (1.0, 1.0)), GridSpec(n=256, preview_n=128, n_max=1024)
    plane = pl.WavePipeline(la1131, glass, source, grid).input_plane(preview=True)
    given = _tem00_input(plane, 5.0, 0.0)
    routed = pl.WavePipeline(la1131, glass, source, grid, input_field=given).build_cache(preview=True)
    assert [leg[0] for leg in routed.chain[-1].frozen(routed.chain[-1].start, routed.chain[-1].length).plan][:1] == [
        "debye_caustic"
    ]
    cases.append((routed, given[0], (2.67, 30.0, 45.0, 51.0, 5.34)))
    cases.append((*_c1(_paraxial(100.0, 150.0), glass, laser), (50.0, 99.0, 100.0, 120.0, 150.0, -5.0)))
    return cases


def test_memo_replays_equal_plain_replays_bit_for_bit(memo_cases):
    """One memo per input field: replays to planes in any order (object side, glass, image side, a caustic Debye leg,
    a waist anchor) give the plain replay's field and warnings bit for bit."""
    for cache, own, planes in memo_cases:
        for field in (own, _tilted(own, 2e-5)):
            memo = {}
            for s in (*planes, *reversed(planes)):
                got = cache.replay(field, s, memo=memo)
                warned = cache.replay_warnings()
                want = cache.replay(field, s)
                np.testing.assert_array_equal(got.u, want.u, err_msg=f"s = {s}")
                assert (got.dx, got.dy, got.s_mm, got.frame) == (want.dx, want.dy, want.s_mm, want.frame)
                assert warned == cache.replay_warnings(), s


def test_memo_resumes_at_the_target_piece(memo_cases, monkeypatch):
    """After a memo replay, a replay of the same field to another plane runs only the target piece: no source-segment
    call, no element map application, the interior entry reused."""
    cache, own, _ = memo_cases[0]
    field, memo = _tilted(own, 2e-5), {}
    cache.replay(field, 30.0, memo=memo)
    cache.replay(field, 2.67, memo=memo)
    pops, maps = [], []
    real_pop, real_apply = Pop4.__call__, inverse_aim.InverseAimOperator._apply

    def count_pop(self, *args, **kw):
        pops.append(1)
        return real_pop(self, *args, **kw)

    def count_apply(self, *args, **kw):
        maps.append(1)
        return real_apply(self, *args, **kw)

    monkeypatch.setattr(Pop4, "__call__", count_pop)
    monkeypatch.setattr(inverse_aim.InverseAimOperator, "_apply", count_apply)
    for s in (cache.at(46.0), cache.at(4.0)):  # the at() queries first, so only the replay is counted
        pops.clear()
        maps.clear()
        cache.replay(field, s.s_mm, memo=memo)
        assert (len(pops), len(maps)) == (1, 0), (s.s_mm, pops, maps)


def test_memo_of_another_cache_raises_and_another_field_resets_it(memo_cases):
    (cache, own, _), (other, other_own, _) = memo_cases[2], memo_cases[0]
    memo = {}
    cache.replay(own, 120.0, memo=memo)
    with pytest.raises(ValueError, match="another cache"):
        other.replay(other_own, 30.0, memo=memo)
    tilted = _tilted(own, 2e-5)
    np.testing.assert_array_equal(cache.replay(tilted, 120.0, memo=memo).u, cache.replay(tilted, 120.0).u)
    assert memo["input"] is tilted


# --- in-glass: lead conditions (W6 B approval) -------------------------------------------------------------------------


def test_the_concentric_lit_step_watch_runs_on_an_in_glass_hop(la1131, glass):
    """N15: an under-sampled in-glass hop (LA1131 filled by w0 = 8 mm on 128², no promotion: residual steps ~π per
    pixel) warns the concentric leg's lit-pixel nyquist on the section, as on any free segment."""
    grid = dataclasses.replace(GRID, auto_promote=False)
    cache = pl.WavePipeline(la1131, glass, LaserSource(WL_UM, (8.0, 8.0), -10.0, (1.0, 1.0)), grid).build_cache()
    for s in (1.6, 3.2, 5.0):
        hop = [t for c, t in cache.warnings_at(s) if c == "nyquist" and t.startswith("[concentric")]
        assert hop and "동심 전달 잔여 위상 Nyquist" in hop[0], (s, cache.warnings_at(s))


def test_in_glass_hop_has_converged_on_la1131_so_its_deviation_is_diffraction(la1131, glass):
    """The AC-18 beam at 512² and 1024²: the hop changes by < HOP_GRID_REL between them, ten times less than its
    distance to the a2 path, and that distance stays the same on both grids (diffraction, not sampling)."""
    source = LaserSource(la1131.wavelengths_um[0], (1.0, 1.0), -50.0, (1.0, 1.0))
    runs = {}
    for n in (512, 1024):
        cache = pl.WavePipeline(la1131, glass, source, GridSpec(n=n, n_max=2048, auto_promote=False)).build_cache()
        runs[n] = (cache, _interior(cache))
    s = 4.8
    hop = {n: runs[n][0].at(s) for n in runs}
    a2 = {n: runs[n][1].build(runs[n][1].a2_s(s))(*runs[n][1].start).field for n in runs}

    def rel(a, b):
        u = np.asarray(a.u, np.complex128)
        return np.linalg.norm(_on_grid(a, b) - u) / np.linalg.norm(u)

    grid_change = rel(hop[1024], hop[512])
    dev = [rel(a2[n], hop[n]) for n in runs]
    assert grid_change < HOP_GRID_REL and dev[0] > 10 * grid_change
    assert dev[1] == pytest.approx(dev[0], rel=0.05)


def test_warm_interiors_makes_every_entry_plane_ahead_of_the_first_section(glass, monkeypatch):
    """``warm_interiors`` (called by the session in the background after ``ready``) makes each glass gap's entry plane
    once, so the first section in a gap is one hop; the build itself makes none (rebuild clock), a second call makes
    nothing, and a set token skips the work."""
    system = _load("45-089")
    source = LaserSource(0.5876, (0.5, 0.5), -10.0, (1.0, 1.0))
    for preview in (False, True):
        cache = pl.WavePipeline(system, glass, source, GRID).build_cache(preview=preview)
        piece = _interior(cache)
        assert piece.entries == {}
        cache.warm_interiors(_Token(True))
        assert piece.entries == {}
        cache.warm_interiors()
        assert sorted(piece.entries) == [0, 1]
        made = dict(piece.entries)
        calls = []
        monkeypatch.setattr(piece, "build", lambda out_s, calls=calls: calls.append(out_s))
        cache.warm_interiors()
        cache.at(1.0)
        cache.at(2.5)
        assert calls == [] and all(piece.entries[i] is made[i] for i in made)
        monkeypatch.undo()


def test_warm_interiors_stays_within_the_callers_fft_thread_budget(monkeypatch):
    """R8 (wave.fft budget): the gap tasks run on ``thread_map``: under ``fft_threads_scope(2)`` at most 2 run at once
    and each sees ``fft_threads() == 1``; every gap is warmed once, with the caller's token."""
    from optray.wave import fft as wfft

    pieces = [pl._Interior(0.0, 1.0, None, None, None, gaps=((0.0, None),) * k) for k in (3, 2)]
    cache = object.__new__(pl.PipelineCache)
    cache._pieces = pieces
    lock, state, seen = threading.Lock(), {"now": 0, "max": 0}, []
    token = _Token(False)

    def recording(piece, i, cancel):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            seen.append((id(piece), i, wfft.fft_threads(), cancel is token))
        threading.Event().wait(0.05)
        with lock:
            state["now"] -= 1

    monkeypatch.setattr(pl, "_warm", recording)
    with wfft.fft_threads_scope(2):
        cache.warm_interiors(token)
    assert state["max"] == 2
    assert sorted((p, i) for p, i, _, _ in seen) == sorted((id(p), i) for p in pieces for i in range(len(p.gaps)))
    assert all(budget == 1 and same for _, _, budget, same in seen)


def test_build_ledger_takes_an_apertured_operators_numeric_share(la1131, glass):
    """I5 R3d N9 / v1.12: LA1131 (r = 12.7 mm apertures) at w = 8 mm, C1 build. a2 clips 0.66 % at the apertures
    (physical, D20: out of the ledger) and its map alone keeps ``map_energy_ratio``; the image-side segment's ledger is
    the source segment's ratio times that numeric share."""
    source = LaserSource(WL_UM, (8.0, 8.0), 0.0, (1.0, 1.0))
    plane = pl.WavePipeline(la1131, glass, source, GRID, "ray").input_plane()
    given = _tem00_input(plane, 8.0, 0.0)
    build = pl._Build(pl.WavePipeline(la1131, glass, source, GRID, "ray", input_field=given), None, False)
    ratios = []
    real = build._apply

    def spy(*args, **kw):
        out = real(*args, **kw)
        ratios.append(out[0].diagnostics["map_energy_ratio"])
        return out

    build._apply = spy
    cache = build.run()
    segs = [p for p in cache._pieces if isinstance(p, pl._Segment)]
    first, last = segs[0], segs[-1]
    source_ratio = pl._power(first.end[0]) / pl._power(first.start[0])
    clipped = pl._power(last.start[0]) / pl._power(first.end[0])
    assert clipped < ratios[0] - 1e-3  # premise: a physical clip well beyond the numeric share
    assert 1.0 - 1e-3 < ratios[0] < 1.0 - 1e-8  # premise: a small numeric share the ledger can see (2.3e-7 here)
    assert last.kept_before / source_ratio == pytest.approx(ratios[0], abs=1e-12)  # the operator's share, not 1


# --- medium_mask: planes clear of the glass skip the sag evaluation (drain: AL100200G section median) --------------


@pytest.mark.parametrize("part", AC18["parts"])
def test_medium_mask_skips_planes_clear_of_the_glass_with_the_same_mask(glass, part, monkeypatch):
    """A plane farther than MASK_CLEAR_MM from a glass gap's bounding cylinder takes the all-False mask without
    evaluating the sags; over the whole s range (and just around every surface) the mask equals the full
    evaluation's, and most planes of the range skip."""
    system = _load(part)
    source = LaserSource(system.wavelengths_um[0], (1.0, 1.0), -50.0, (1.0, 1.0))
    cache = pl.WavePipeline(system, glass, source, dataclasses.replace(GRID, auto_promote=False)).build_cache(
        preview=True
    )
    lo, hi = cache.s_range()
    labels = [p.lo for p in cache._pieces] + [p.hi for p in cache._pieces]
    planes = [
        *np.linspace(lo, hi, 120),
        *(b + e for b in labels for e in (-0.2, -0.05, 0.05, 0.2) if lo <= b + e <= hi),
    ]
    fast = [cache.medium_mask(float(s)) for s in planes]
    skipped = sum(
        cache._misses(gap, pl._axes(cache.at(float(s)).frame)[2], pl._axes(cache.at(float(s)).frame)[3])
        for s in planes[:120]
        for gap in cache._gaps
    )
    monkeypatch.setattr(pl.PipelineCache, "_misses", lambda *args: False)
    for s, mask in zip(planes, fast, strict=True):
        np.testing.assert_array_equal(mask, cache.medium_mask(float(s)), err_msg=f"s = {s}")
    assert any(m.any() for m in fast)  # premise: some planes cut the glass
    assert skipped > 0.6 * 120 * len(cache._gaps)


# --- in-flight dedup in _query (perf-session: build_section fans ideal_at / medium_mask out to helpers) --------------


def _slow_evaluate(monkeypatch, calls, release, fail_first=False):
    real = pl.PipelineCache._evaluate

    def evaluate(self, s):
        calls.append(s)
        release.wait(5.0)
        if fail_first and len(calls) == 1:
            raise RuntimeError("evaluation failed")
        return real(self, s)

    monkeypatch.setattr(pl.PipelineCache, "_evaluate", evaluate)


@pytest.fixture(scope="module")
def dedup_cache(glass, la1131):
    laser = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    return pl.WavePipeline(la1131, glass, laser, GRID).build_cache(preview=True)


def _run(targets):
    threads = [threading.Thread(target=t) for t in targets]
    for t in threads:
        t.start()
    return threads


def test_concurrent_queries_of_one_plane_evaluate_it_once(dedup_cache, monkeypatch):
    """Callers of a plane that is being evaluated wait for it and take the same LRU value (at, ideal_at,
    medium_mask, warnings_at together); the result equals a plain evaluation bit for bit."""
    cache, s = dedup_cache, 31.25
    want = cache._evaluate(s)
    calls, release, got = [], threading.Event(), []
    _slow_evaluate(monkeypatch, calls, release)
    threads = _run(
        [lambda: got.append(cache.at(s)), lambda: got.append(cache.at(s)), lambda: cache.ideal_at(s)]
        + [lambda: cache.medium_mask(s), lambda: cache.warnings_at(s)]
    )
    time.sleep(0.2)
    release.set()
    for t in threads:
        t.join(10.0)
    assert calls == [s]
    assert got[0] is got[1]
    np.testing.assert_array_equal(got[0].u, want[0].u)


def test_a_waiter_evaluates_itself_when_the_evaluation_raises(dedup_cache, monkeypatch):
    cache, s = dedup_cache, 33.5
    calls, release, outcome = [], threading.Event(), []

    def query():
        try:
            outcome.append(cache.at(s))
        except RuntimeError as exc:
            outcome.append(exc)

    _slow_evaluate(monkeypatch, calls, release, fail_first=True)
    threads = _run([query, query])
    time.sleep(0.2)
    release.set()
    for t in threads:
        t.join(10.0)
    assert not any(t.is_alive() for t in threads)
    assert calls == [s, s] and sum(isinstance(o, RuntimeError) for o in outcome) == 1
    assert cache._running == {}


def test_queries_of_different_planes_do_not_wait_for_each_other(dedup_cache, monkeypatch):
    cache = dedup_cache
    calls, release = [], threading.Event()
    _slow_evaluate(monkeypatch, calls, release)
    threads = _run([lambda: cache.at(35.0), lambda: cache.at(36.0)])
    deadline = time.monotonic() + 5.0
    while len(calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(calls) == [35.0, 36.0]  # both evaluating at once
    release.set()
    for t in threads:
        t.join(10.0)


def test_the_built_hand_off_equals_handoff_plan_on_every_segment(replay_cases, memo_cases, glass, la1131):
    """The build takes a segment's concentric → ASM hand-off from its recorded legs when no concentric leg ran (the
    answer handoff_plan gives then) and asks handoff_plan otherwise: equal to handoff_plan on every segment of the
    replay cases, the memo cases (routed caustic build, PARAXIAL focus) and a promoted plane wave."""
    caches = [c for c, _ in replay_cases] + [c for c, _, _ in memo_cases]
    caches.append(pl.WavePipeline(la1131, glass, PlaneWaveSource(WL_UM, 8.0), GridSpec(n=128, n_max=512)).build_cache())
    kinds = set()
    for cache in caches:
        for seg in _segments(cache):
            again = seg.prop.handoff_plan(seg.start[0], seg.start[1], seg.length)
            assert seg.prop.handoff == again, (seg.lo, seg.hi)
            kinds |= {leg[0] for leg in seg.plans[(id(seg.start[0]), seg.length)].plan}
    assert "concentric" in kinds and kinds - {"concentric"}  # both branches ran


# --- cancel polls between a build's heavy calls (I6 R2: a cancelled 1024² build ran on for > 2 s) ---------------------


def test_a_build_polls_its_token_between_every_heavy_call_and_stops_at_the_first_cancelled_poll(
    la1131, glass, monkeypatch
):
    """The build polls between its heavy calls (envelope, route fit, operator, Fresnel padding, segment call, hand-off,
    waist call), not only between operators. A token set at its k-th poll ends the build there for every k: no later
    operator or pop4 call starts. Polls touch no value (the uncancelled cache equals a plain build)."""
    from concurrent.futures import CancelledError

    source = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    heavy, state = [], {"cancelled": False}
    real_pop, real_build = Pop4.__call__, pl._Build._operator

    def pop(self, *args, **kw):
        heavy.append(("pop4", state["cancelled"]))
        return real_pop(self, *args, **kw)

    def operator(self, *args, **kw):
        op = real_build(self, *args, **kw)

        def call(*a, **k):
            heavy.append(("operator", state["cancelled"]))
            return op(*a, **k)

        return call

    class Token:
        def __init__(self, at):
            self.at, self.polls = at, 0

        def is_cancelled(self):
            self.polls += 1
            state["cancelled"] = self.at is not None and self.polls >= self.at
            return state["cancelled"]

    monkeypatch.setattr(Pop4, "__call__", pop)
    monkeypatch.setattr(pl._Build, "_operator", operator)
    plain = pl.WavePipeline(la1131, glass, source, GRID).build_cache(cancel=Token(None))
    total = Token(None)
    again = pl.WavePipeline(la1131, glass, source, GRID).build_cache(cancel=total)
    np.testing.assert_array_equal(again.at(30.0).u, plain.at(30.0).u)
    calls = sum(1 for _ in heavy) // 2
    assert total.polls >= 8 and total.polls >= calls  # a poll per heavy call, not one per operator (was 3)
    for k in range(1, total.polls + 1):
        heavy.clear()
        state["cancelled"] = False
        with pytest.raises(CancelledError):
            pl.WavePipeline(la1131, glass, source, GRID).build_cache(cancel=Token(k))
        assert not any(after for _, after in heavy), (k, heavy)


def _polled_build(build, token):
    """Run ``build(token)`` with a token that records which function polled it (the caller of is_cancelled)."""
    import sys

    callers = []

    class Token:
        def is_cancelled(self):
            frame = sys._getframe(1)
            if frame.f_code.co_name == "poll":
                frame = frame.f_back
            callers.append(frame.f_code.co_qualname)
            return token(len(callers))

    return build(Token()), callers


def test_the_build_scope_reaches_the_polls_inside_pop4_legs_and_propagators(glass, la1131):
    """``build_cache`` runs in ``wave.cancel.scope(cancel)``: pop4 polls per leg, the two-step Fresnel per step, the
    concentric transfer and the caustic Debye leg between their FFT stages, a2 per Newton iteration, continuation
    pass and aperture surface; the build with a never-set token equals the
    plain build bit for bit, and a token set at any poll ends the build with CancelledError."""
    from concurrent.futures import CancelledError

    laser = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    source5, grid5 = LaserSource(WL_UM, (5.0, 5.0), 0.0, (1.0, 1.0)), GridSpec(n=256, preview_n=128, n_max=1024)
    given5 = _tem00_input(pl.WavePipeline(la1131, glass, source5, grid5).input_plane(preview=True), 5.0, 0.0)
    builds = [
        lambda tok: pl.WavePipeline(la1131, glass, laser, GRID).build_cache(cancel=tok),
        lambda tok: pl.WavePipeline(_paraxial(100.0, 150.0), glass, laser, GRID).build_cache(cancel=tok),
        lambda tok: pl.WavePipeline(la1131, glass, source5, grid5, input_field=given5).build_cache(tok, preview=True),
    ]
    seen = set()
    for build in builds:
        cache, callers = _polled_build(build, lambda k: False)
        seen |= set(callers)
        plain = build(None)
        for s in (2.0, 30.0, 46.0, 99.0):
            if plain.s_range()[0] <= s <= plain.s_range()[1]:
                np.testing.assert_array_equal(cache.at(s).u, plain.at(s).u)
        for k in (1, len(callers) // 2, len(callers)):
            with pytest.raises(CancelledError):
                _polled_build(build, lambda n, k=k: n >= k)
    pollers = ("Pop4.__call__", "TwoStepFresnel.__call__", "ConcentricTransfer.__call__", "_caustic_debye")
    pollers += ("InverseAimOperator._newton", "InverseAimOperator._map", "InverseAimOperator._apply")
    for poller in pollers:
        assert poller in seen, (poller, sorted(seen))


@pytest.mark.perf
@pytest.mark.parametrize("n", [512, 1024])
@pytest.mark.parametrize("part", AC18["parts"])
def test_a_cancelled_ac18_build_ends_within_the_cancel_deadline(glass, part, n):
    """I6 R2: the AC-18 build (w0 1 mm, waist s = −50, no promotion) cancelled at 25/50/75 % of its own build time
    ends (CancelledError) within CANCEL_DEADLINE_S of the cancel."""
    from concurrent.futures import CancelledError

    from optray.contracts.engine_api import CANCEL_DEADLINE_S

    system = _load(part)
    source = LaserSource(system.wavelengths_um[0], (1.0, 1.0), -50.0, (1.0, 1.0))
    pipe = pl.WavePipeline(system, glass, source, GridSpec(n=n, preview_n=256, auto_promote=False))
    t0 = time.perf_counter()
    pipe.build_cache()
    full = time.perf_counter() - t0

    class Token:
        def __init__(self):
            self.set_at = []

        def set(self):
            self.set_at.append(time.perf_counter())

        def is_cancelled(self):
            return bool(self.set_at)

    for frac in (0.25, 0.5, 0.75):
        token = Token()
        timer = threading.Timer(frac * full, token.set)
        timer.start()
        with pytest.raises(CancelledError):
            pipe.build_cache(cancel=token)
        late = time.perf_counter() - token.set_at[0]
        timer.cancel()
        assert late <= CANCEL_DEADLINE_S, f"{part} n {n} at {frac:.0%}: ended {late:.3f} s after the cancel"


# --- in-glass aperture-edge warning (user decision 2026-10-23) ------------------------------------------------------


@pytest.mark.parametrize("part", AC18["parts"])
def test_in_glass_sections_warn_once_where_an_element_aperture_clips_the_beam(glass, part, monkeypatch):
    """The AC-18 beam: 45-089's apertures clip 4.5 % (≥ EDGE_CLIP_WARN_REL) and each of its in-glass sections and
    replays carries exactly one aperture-edge nyquist; LA1131 and AL100200G (clip 0) none. The fields are those of
    the build without the warning, bit for bit."""
    system = _load(part)
    source = LaserSource(system.wavelengths_um[0], (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=256, preview_n=128, auto_promote=False)
    plane = pl.WavePipeline(system, glass, source, grid).input_plane()
    given = _tem00_input(plane, 1.0, -50.0, source.wl_um)
    cache = pl.WavePipeline(system, glass, source, grid, input_field=given).build_cache()
    piece = _interior(cache)
    ends = [a for a, _ in piece.gaps] + [piece.a2_s(piece.hi)]
    planes = [a + f * (b - a) for a, b in zip(ends, ends[1:], strict=False) for f in (0.0, 0.5, 0.9)]
    expect = 1 if part == "45-089" else 0
    fields = {}
    for s in planes:
        edge = [w for w in cache.warnings_at(s) if w[0] == "nyquist" and "구경 가장자리 회절 표본 부족" in w[1]]
        assert len(edge) == expect, (s, edge)
        out = cache.replay(given[0], s)
        assert sum("구경 가장자리 회절" in t for _, t in cache.replay_warnings()) == expect, s
        fields[s] = (np.asarray(cache.at(s).u).copy(), np.asarray(out.u).copy())
    if expect:
        clip = 1.0 - piece.entry(0)[0].diagnostics["energy_ratio"] / piece.entry(0)[0].diagnostics["map_energy_ratio"]
        assert clip >= pl.EDGE_CLIP_WARN_REL
    monkeypatch.setattr(pl, "EDGE_CLIP_WARN_REL", math.inf)  # no warning: the same fields
    plain = pl.WavePipeline(system, glass, source, grid, input_field=given).build_cache()
    for s, (at, rep) in fields.items():
        np.testing.assert_array_equal(plain.at(s).u, at)
        np.testing.assert_array_equal(plain.replay(given[0], s).u, rep)
        assert not any("구경 가장자리" in t for _, t in plain.warnings_at(s))


# --- routing fit objective written out (drain #3: 45-089 preview clock) ---------------------------------------------


def test_route_fit_equals_the_sphere_cosines_objective_bit_for_bit():
    """fit_route's Nelder-Mead objective shares sphere_cosines' common terms but performs the same operations in the
    same order: on random ray sets every RouteFit field equals a fit whose objective calls sphere_cosines."""
    import scipy.optimize

    from optray.wave import pilot_m2

    def reference(xy, u, weight, n, k0, m2_in=1.0):
        lit = weight >= pilot_m2.LIT_WEIGHT * float(weight.max(initial=0.0))
        x, y, ux, uy = xy[lit, 0], xy[lit, 1], u[lit, 0], u[lit, 1]

        def worst(c):
            a, b = pilot_m2.sphere_cosines(x, y, (float(c[0]), float(c[1])))
            return float(np.max(np.hypot(ux - n * a, uy - n * b)))

        return worst

    rng = np.random.default_rng(7)
    for _ in range(60):
        m = int(rng.integers(5, 1500))
        xy = rng.normal(0.0, 3.0, (m, 2))
        c = rng.normal(0.0, 0.05, 2)
        u = 1.5 * np.stack(pilot_m2.sphere_cosines(xy[:, 0], xy[:, 1], (c[0], c[1])), 1) + rng.normal(0, 1e-4, (m, 2))
        args = (xy, u, rng.uniform(0.0, 1.0, m), 1.5, 9930.0, float(rng.uniform(1.0, 3.0)))
        seen = []
        real = scipy.optimize.minimize

        def spy(fun, x0, seen=seen, real=real, **kw):
            seen.append(fun)
            return real(fun, x0, **kw)

        pilot_m2.minimize = spy
        try:
            got = pilot_m2.fit_route(*args)
        finally:
            pilot_m2.minimize = real
        want = reference(*args)
        for probe in [c, c * 0.9, np.zeros(2), rng.normal(0.0, 0.1, 2)]:
            assert seen[0](probe) == want(probe)
        assert got is not None


def test_a_token_set_during_warm_stops_the_running_entry_and_stores_nothing(glass):
    """warm_interiors runs each gap's entry in ``wave.cancel.scope(token)``: a token set at the k-th poll of a running
    entry (the a2 operator's Newton/aperture/apply polls) stops it there; no entry is stored, the next gap is skipped,
    and a later at(s) makes its own, equal to a fresh cache's."""
    from optray.wave import fft as wfft

    system = _load("45-089")
    source = LaserSource(0.5876, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, auto_promote=False)
    fresh = pl.WavePipeline(system, glass, source, grid).build_cache()
    want = {s: np.asarray(fresh.at(s).u).copy() for s in (1.0, 2.5)}

    class Token:
        def __init__(self, at, piece=None):
            self.at, self.piece, self.polls, self.gap0_done_at = at, piece, 0, None

        def is_cancelled(self):
            self.polls += 1
            if self.piece is not None and self.gap0_done_at is None and 0 in self.piece.entries:
                self.gap0_done_at = self.polls  # the first poll after gap 0's entry was stored
            return self.at is not None and self.polls >= self.at

    probe = pl.WavePipeline(system, glass, source, grid).build_cache()
    full = Token(None, _interior(probe))
    with wfft.fft_threads_scope(1):  # serial gap tasks: gap 0's polls come first
        probe.warm_interiors(full)
    gap0 = full.gap0_done_at - 1  # polls up to and including gap 0's entry (its pre-start check is poll 1)
    assert gap0 > 5 and sorted(_interior(probe).entries) == [0, 1]
    for k in (2, gap0 // 2, gap0):
        cache = pl.WavePipeline(system, glass, source, grid).build_cache()
        token = Token(k)
        with wfft.fft_threads_scope(1):
            cache.warm_interiors(token)
        piece = _interior(cache)
        assert token.polls == k + 1, k  # stopped at its k-th poll; gap 1's pre-start check skipped it
        assert piece.entries == {} and piece.replay_ops == {}, k
        for s, u in want.items():
            np.testing.assert_array_equal(cache.at(s).u, u)
        assert sorted(piece.entries) == [0, 1]


def test_route_fit_keeps_each_objective_point_and_gives_the_unkept_fit_bit_for_bit(monkeypatch):
    """Nelder-Mead asks for the same few points again once its simplex has shrunk to the float resolution (45-089
    preview: 1304 calls, 270 distinct points): the objective keeps each point's value. Every RouteFit field equals the
    fit whose Nelder-Mead runs the plain sphere_cosines objective (every call recomputed), on random ray sets."""
    import scipy.optimize

    from optray.wave import pilot_m2

    rng = np.random.default_rng(11)
    real = scipy.optimize.minimize
    for _ in range(40):
        m = int(rng.integers(5, 1500))
        xy = rng.normal(0.0, 3.0, (m, 2))
        c = rng.normal(0.0, 0.05, 2)
        u = 1.5 * np.stack(pilot_m2.sphere_cosines(xy[:, 0], xy[:, 1], (c[0], c[1])), 1) + rng.normal(0, 1e-4, (m, 2))
        weight, n = rng.uniform(0.0, 1.0, m), 1.5
        args = (xy, u, weight, n, 9930.0, float(rng.uniform(1.0, 3.0)))
        kept = pilot_m2.fit_route(*args)
        lit = weight >= pilot_m2.LIT_WEIGHT * float(weight.max())
        x, y, ux, uy = xy[lit, 0], xy[lit, 1], u[lit, 0], u[lit, 1]

        def plain(cc, x=x, y=y, ux=ux, uy=uy, n=n):
            a, b = pilot_m2.sphere_cosines(x, y, (float(cc[0]), float(cc[1])))
            return float(np.max(np.hypot(ux - n * a, uy - n * b)))

        monkeypatch.setattr(pilot_m2, "minimize", lambda fun, x0, plain=plain, **kw: real(plain, x0, **kw))
        again = pilot_m2.fit_route(*args)
        monkeypatch.undo()
        assert (kept.curvature, kept.m2, kept.residual) == (again.curvature, again.m2, again.residual)
        np.testing.assert_array_equal(kept.q, again.q)


# --- s_end_mm: an appended free segment past the image surface (W7, contract v1.14 set_s_end; lead design) ----------


def _old_range_planes(cache):
    lo, hi = cache.s_range()
    labels = sorted({p.lo for p in cache._pieces} | {p.hi for p in cache._pieces})
    return sorted({*np.linspace(lo, hi, 9).tolist(), *labels, 2.67, 0.5 * (lo + hi)})


def test_s_end_appends_one_free_segment_and_keeps_every_old_plane_bitwise(la1131, glass):
    """``s_end_mm`` past the image-surface label appends one free segment for the planes image label → s_end; it starts
    on the last surface like the last free segment (its own route, windows, pilot and warnings over that whole span;
    the last segment is not touched); ``s_range()`` ends at s_end. Every plane of the old range, the image label included (its field
    is still the end of the segment before it), gives the same field and warnings bit for bit, and so do replays of
    the build's own input; None or an end not past the image label is today's cache."""
    source = LaserSource(WL_UM, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, n_max=512)
    plane = pl.WavePipeline(la1131, glass, source, grid).input_plane()
    given = _tem00_input(plane, 1.0, -50.0)
    base = pl.WavePipeline(la1131, glass, source, grid, input_field=given).build_cache()
    image = base.s_range()[1]
    for same in (None, image, image - 1.0):
        assert pl.WavePipeline(
            la1131, glass, source, grid, input_field=given, s_end_mm=same
        ).build_cache().s_range() == (base.s_range())
    ext = pl.WavePipeline(la1131, glass, source, grid, input_field=given, s_end_mm=image + 30.0).build_cache()
    assert ext.s_range() == (base.s_range()[0], image + 30.0)
    appended, before = ext._pieces[-1], ext._pieces[-2]
    assert isinstance(appended, pl._Segment) and appended.branch and len(ext._pieces) == len(base._pieces) + 1
    assert (appended.lo, appended.hi) == (before.lo, image + 30.0)  # from the last surface: its own whole span
    assert appended.length == pytest.approx(before.length + 30.0) and appended.start[1] is not before.end[1]
    for s in _old_range_planes(base):
        a, b = base.at(s), ext.at(s)
        np.testing.assert_array_equal(b.u, a.u, err_msg=f"s = {s}")
        assert (b.dx, b.dy, b.s_mm, b.frame, b.representation) == (a.dx, a.dy, a.s_mm, a.frame, a.representation)
        assert ext.warnings_at(s) == base.warnings_at(s), s
        np.testing.assert_array_equal(ext.replay(given[0], s).u, base.replay(given[0], s).u)
    for s in (image + 1.0, image + 15.0, image + 30.0):  # the new planes: one field each, its own replay equal
        np.testing.assert_array_equal(ext.replay(given[0], s).u, ext.at(s).u)
        assert ext.at(s).s_mm == s


@pytest.mark.parametrize(
    ("source", "abcd"),
    [
        (LaserSource(0.6328, (1.0, 1.0), -50.0, (1.0, 1.0)), True),  # AC-11's beam: paraxial, ABCD holds
        (LaserSource(1.030, (2.5, 2.5), 0.0, (1.0, 1.0)), False),  # CARBIDE-like: LA1131's spherical aberration
    ],
    ids=["ac11_beam", "carbide_like"],
)
def test_the_appended_segment_is_the_build_with_the_image_surface_moved_to_s_end(la1131, glass, source, abcd):
    """The appended segment starts where the last free segment starts (the last surface), with its own route,
    windows and focus padding over the whole span to s_end: past the image label its planes equal, bit for bit, a
    build whose image surface sits at s_end (no frozen window of the image plane in between). On AC-11's beam the
    second-moment radius at the ABCD output waist and around it agrees with ABCD q within [ac11].tol_rel (±2 %); the CARBIDE-like 5 mm beam is aberrated by LA1131, so only the moved-surface equality is asserted."""
    from optray.engine.session import laser_envelope
    from optray.wave.metrics import second_moment_radius

    with (DATA / "ac_constants.toml").open("rb") as fh:
        tol = tomllib.load(fh)["ac11"]["tol_rel"]
    grid = GridSpec(n=256, preview_n=128)
    image = pl.WavePipeline(la1131, glass, source, grid).build_cache().s_range()[1]
    s = np.linspace(image, image + 80.0, 4001)
    s_w = float(s[int(np.argmin(laser_envelope(la1131, glass, source, s)[0]))])
    end = max(s_w + 10.0, image + 15.0)
    ext = pl.WavePipeline(la1131, glass, source, grid, s_end_mm=end).build_cache()
    last = len(la1131.surfaces) - 2
    surfaces = tuple(
        dataclasses.replace(x, thickness=x.thickness + (end - image)) if x.index == last else x for x in la1131.surfaces
    )
    moved = pl.WavePipeline(dataclasses.replace(la1131, surfaces=surfaces), glass, source, grid).build_cache()
    assert ext.s_range()[1] == pytest.approx(moved.s_range()[1], abs=1e-9)
    planes = (image + 0.5 * (s_w - image), s_w, s_w + 3.0, 0.5 * (s_w + end), end)
    for q in planes:
        a, b = ext.at(q), moved.at(q)
        np.testing.assert_array_equal(a.u, b.u, err_msg=f"s = {q}")
        assert (a.dx, a.dy) == (b.dx, b.dy)
        assert {c for c, _ in ext.warnings_at(q)} == {c for c, _ in moved.warnings_at(q)}
        if abcd:
            want = laser_envelope(la1131, glass, source, np.array([q]))[0][0]
            assert float(np.asarray(second_moment_radius(a))[0]) == pytest.approx(want, rel=tol), q


@pytest.mark.parametrize("promote", [False, True], ids=["fixed_grid", "auto_promote"])
def test_replays_past_the_image_label_land_on_the_builds_grid(la1131, glass, promote):
    """Drain #6 (correctness): a replay of another input (a wider TEM00, as a GSM mode is) through the appended
    segment runs the build's frozen plan with its grids, the Debye leg's focal grid included: its field has at(s)'s
    shape, pitch and frame and no "격자 간격" note, as on the old range; the build's own input still gives at(s) bit
    for bit. (The Debye leg used to pick its focal pitch from each input's NA: every mode landed on its own grid, was
    resampled by GsmCache and warned nyquist.)"""
    source = LaserSource(WL_UM, (1.0, 1.0), -50.0, (1.0, 1.0))
    grid = GridSpec(n=128, preview_n=64, n_max=512, auto_promote=promote)
    plane = pl.WavePipeline(la1131, glass, source, grid).input_plane()
    given = _tem00_input(plane, 1.0, -50.0)
    image = pl.WavePipeline(la1131, glass, source, grid, input_field=given).build_cache().s_range()[1]
    ext = pl.WavePipeline(la1131, glass, source, grid, input_field=given, s_end_mm=image + 15.0).build_cache()
    assert any(row[0] == "debye" for prop in ext._pieces[-1].plans.values() for row in prop.plan)
    other = _tem00_input(plane, 1.15, -50.0)[0]
    for s in (image - 2.0, image, image + 2.0, image + 8.0, image + 15.0):
        ref = ext.at(s)
        out = ext.replay(other, s)
        assert (out.u.shape, out.dx, out.dy, out.frame) == (ref.u.shape, ref.dx, ref.dy, ref.frame), s
        assert not [t for _, t in ext.replay_warnings() if "격자 간격" in t], s
        np.testing.assert_array_equal(ext.replay(given[0], s).u, ref.u, err_msg=f"s = {s}")
