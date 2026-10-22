"""Wave pipeline against independent oracles (I5 R3b review M2-M4, L7): routed beams (W5 P3) against a traced ray
fan, and the replay (contract v1.9 C2) power accounting: a replay never loses power silently.

Ray-fan oracle. ``optray.trace.tracer.trace`` (Newton intersection, vector Snell) is the geometric model of the
system; the pipeline's free segments after an element (pop4 legs, routing pilot, windows, anchors, hand-off) never
call it. The a2 element operator does trace rays, so both models share the field just after the lens (they agree to
1e-4 there) and the comparison tests what P3 changed: the walk from the lens exit. Second moments of a scalar field
in free space follow x(s) = x + s·k_x/k_z exactly, as straight rays do, so the second-moment radius of the wave
equals that of the intensity-weighted ray fan at every plane, up to the diffraction term (σ ≈ λ/(4π·σ_u) ≈ 1 µm here,
against ≥ 29 µm of aberrated spot) and the fan's quadrature (301² rays on a 0.08 mm grid of a Gaussian, < 1e-4).
"""

import dataclasses
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.hermite import hermval

from optray.contracts.optics_types import IDENTITY_FRAME, RayBundle
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource
from optray.contracts.wave_types import DEBYE_THRESHOLD_RAD, Field, GridSpec, pilot_from_waist
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.wave import pipeline as pl
from optray.wave.propagators.pop4 import debye_estimate_rad
from tests.unit.wave._exact_asm import grid_coords, second_moment_radii

_AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
TOL_POWER = _AC["ac10"]["tol_rel_power"]  # = ENERGY_LOSS_WARN_REL: a power change above this must be warned
TOL_RADIUS = _AC["ac08"]["tol_rel"]  # second-moment radius vs its oracle
DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"
GRID = GridSpec(n=128, preview_n=64, n_max=512)
WL_UM = 0.6328
LA1131_EXIT_S = 5.34  # plano face of LA1131 (curved side first)
LA1131_BFL_MM = 46.3  # Thorlabs back focal length from the plano face (AGENTS.md, spec PDF)
FAN_HALF_MM, FAN_N = 12.0, 301  # ray fan over the 25.4 mm lens (the Gaussian w = 5 keeps < 1e-10 beyond 12 mm)
SHIFT_TOL_REL = (
    0.02  # numerics only (no AC key): a tilted beam's centroid vs its geometric chief, as test_pipeline's f·θ
)


@pytest.fixture(scope="module")
def glass():
    return default_glass_provider()


def _power(field):
    return float(np.sum(np.abs(field.u.astype(np.complex128)) ** 2)) * field.dx * field.dy


def _radii(field):
    return second_moment_radii(np.abs(field.u.astype(np.complex128)) ** 2, field.dx, field.dy)


def _paraxial(f_mm, length_mm):
    return build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, f_mm, length_mm), make_surface(2)],
        wavelengths_um=(WL_UM,),
    )


def _cache(system, glass, source, grid=GRID, **kw):
    return pl.WavePipeline(system, glass, source, grid, "ray", **kw).build_cache()


def _plane_field(plane, u):
    u = np.asarray(u, np.complex64)
    return Field(u, plane.dx_mm, plane.dy_mm, WL_UM, plane.n, plane.s_mm, "plane", None, None, plane.frame)


def _disc_input(plane, a):
    """The plane-wave source's own field (anti-aliased disc of radius ``a``) rebuilt from the plane query."""
    return _plane_field(plane, pl._disc(a, plane.shape, plane.dx_mm, plane.dy_mm))


def _tilted(field, sin_x):
    """``field`` tilted by the direction cosine ``sin_x`` along x (phase −k0·x·sinθ, D18)."""
    x, _ = grid_coords(field.u.shape, field.dx, field.dy)
    return dataclasses.replace(field, u=(field.u * np.exp(-1j * field.k0_per_mm * sin_x * x)).astype(np.complex64))


def _tem00_input(plane, w, waist_s):
    """TEM00 of waist ``w`` at ``waist_s`` on the input plane and its pilot."""
    x, y = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    pilot = pilot_from_waist((w, w), (waist_s, waist_s), plane.s_mm, plane.n, WL_UM, plane.frame)
    q_inv = 1.0 / complex(pilot.Q[0, 0])
    return _plane_field(plane, np.exp(-0.5j * pilot.k0_per_mm * (x * x + y * y) * q_inv)), pilot


def _is_loss_nyquist(code, text):
    """A replay ``nyquist`` that reports power (전력) leaving a frozen window or a crop (module docstring "Replay").
    A tilt, sampling or pitch ``nyquist`` says nothing about power (lane pilot-m2 at 5090806: HG60 loses 2.7 % with
    only those)."""
    return code == "nyquist" and "전력" in text


def _loss_warnings(cache):
    """The last replay's power-loss warnings: ``energy_loss`` or a power-loss ``nyquist``."""
    return [
        (code, text) for code, text in cache.replay_warnings() if code == "energy_loss" or _is_loss_nyquist(code, text)
    ]


def _lossy(cache, field_in, out):
    """(``out``'s power over ``field_in``'s, the replay's power-loss warnings)."""
    return _power(out) / _power(field_in), _loss_warnings(cache)


def _ray_fan_radii(system, glass, w, last_row, planes):
    """Second-moment radii (x, y) of the Gaussian-weighted (intensity exp(−2r²/w²), waist on SURF 1) ray fan of a
    collimated beam on the planes ``s`` (= global z for these on-axis systems, D19), from the rays leaving the trace
    row ``last_row`` (the last glass surface) along straight lines."""
    g = np.linspace(-FAN_HALF_MM, FAN_HALF_MM, FAN_N)
    gx, gy = np.meshgrid(g, g)
    keep = np.hypot(gx, gy) <= FAN_HALF_MM
    x0, y0 = gx[keep], gy[keep]
    rays = RayBundle(np.stack([x0, y0, np.full_like(x0, -1.0)], 1), np.tile([0.0, 0.0, 1.0], (x0.size, 1)), WL_UM)
    res = trace(system, rays, glass, start_surface=1)
    assert res.valid.all()  # every ray passes (no aperture, inside the semi-diameters)
    p, d = res.pos[last_row], res.dir[last_row]
    weight = np.exp(-2.0 * (x0 * x0 + y0 * y0) / (w * w))
    out = []
    for s in planes:
        q = p + ((s - p[:, 2]) / d[:, 2])[:, None] * d
        mean = weight @ q[:, :2] / weight.sum()
        var = weight @ (q[:, :2] - mean) ** 2 / weight.sum()
        out.append(tuple(2.0 * np.sqrt(var)))
    return out


def _radius_errors(cache, fan, planes):
    """{s: (rel error x, rel error y)} of the wave's second-moment radii against the ray fan's."""
    errors = {}
    for s, (rx, ry) in zip(planes, fan, strict=True):
        wx, wy = _radii(cache.at(s))
        errors[s] = (wx / rx - 1.0, wy / ry - 1.0)
    return errors


# --- M2 / P3: the routed LA1131 beam against a traced ray fan ----------------------------------------------------

P3_W_MM = 5.0  # AC-11-style collimated laser filling LA1131 (embedded M² ≈ 120 > M2_ROUTE_MIN: routed)


@pytest.fixture(scope="module")
def la1131():
    result = pl._resolve("load_zmx")(DATA / "LA1131.zmx")
    assert result.ok, result.message
    return result.system


@pytest.fixture(scope="module")
def routed_la1131(la1131, glass):
    """W5 P3 acceptance build: w = 5 mm laser, waist on SURF 1, full tier (GridSpec())."""
    cache = _cache(la1131, glass, LaserSource(WL_UM, (P3_W_MM, P3_W_MM), 0.0, (1.0, 1.0)), grid=GridSpec())
    assert cache._pieces[-1].ideal is not None  # premise: the routing pilot walks the image-side segment
    return cache


def test_routed_la1131_radius_matches_a_traced_ray_fan_before_the_focus(la1131, glass, routed_la1131):
    """P3 accuracy (I5 R3b M2): from the lens exit towards the focus (s = 10, 30, 44; BFL at 51.64) the routed beam's
    second-moment radius equals the ray fan's within [ac08].tol_rel (measured ≤ 0.4 %)."""
    planes = (10.0, 30.0, 44.0)
    errors = _radius_errors(routed_la1131, _ray_fan_radii(la1131, glass, P3_W_MM, 2, planes), planes)
    assert max(abs(e) for pair in errors.values() for e in pair) <= TOL_RADIUS, errors


# --- L7: m2_in composition through a second aberrating element ----------------------------------------------------

WEAK_CURV = 1.0 / 500.0  # N-BK7 plano-convex, f ≈ 970 mm: its own aberration is small next to LA1131's


@pytest.fixture(scope="module")
def two_elements():
    """LA1131 (curved side first) and, 3 mm after its plano face, a weak N-BK7 element (R 500 mm, 3 mm thick)."""
    bk7 = {"glass_name": "N-BK7", "model_glass": None}
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1.0 / 25.75, thickness=5.34, semi_diameter=12.7, **bk7),
            make_surface(2, thickness=3.0, semi_diameter=12.7),
            make_surface(3, curv=WEAK_CURV, thickness=3.0, semi_diameter=12.7, **bk7),
            make_surface(4, thickness=50.0, semi_diameter=12.7),
            make_surface(5),
        ],
        wavelengths_um=(WL_UM,),
    )


def test_second_element_carries_the_incoming_m2_into_its_routing_pilot(two_elements, glass):
    """I5 R3b L7: after the weak element the beam still carries LA1131's spread. The second routing fit adds it
    (m2_in) to its own; without it the fit sees only the weak element's residual (embedded M² 32 instead of 124), the
    image-side windows and anchors follow a too-narrow pilot, and the radius before the focus drifts 3-5 % off. The
    beam radius from just after the second element towards the focus (s = 15 … 44; focus near 51) must equal that
    of the ray fan traced through both elements within [ac08].tol_rel (measured ≤ 1.1 %)."""
    cache = _cache(two_elements, glass, LaserSource(WL_UM, (P3_W_MM, P3_W_MM), 0.0, (1.0, 1.0)), grid=GridSpec())
    routed = [p.ideal is not None for p in cache._pieces if isinstance(p, pl._Segment)]
    assert routed[-2:] == [True, True]  # premise: both elements route (the second through m2_in > 1)
    planes = (15.0, 25.0, 35.0, 40.0, 44.0)
    errors = _radius_errors(cache, _ray_fan_radii(two_elements, glass, P3_W_MM, 4, planes), planes)
    assert max(abs(e) for pair in errors.values() for e in pair) <= TOL_RADIUS, errors


# --- M3: replay power-loss warnings ---------------------------------------------------------------------------------


def test_tilted_replay_past_the_frozen_focus_keeps_power_or_warns(glass):
    """I5 R3b M3, the dropped P2 part (a), conditioned on physics rather than on the code version: a 10 mm plane-wave
    disc on an f = 100 mm PARAXIAL build, replayed with a 4e-4 tilt (0.39 rad/px on the input grid, under the tilt
    rule) to the focus and past it, either keeps 1 − tol_rel_power of the input power or warns. On int/i5 before
    fresnel2-grid the frozen fresnel2 focus window follows the on-axis spot and keeps 0.3 % (warned); after it the
    power stays (lane pilot-m2 with fresnel2-grid: 1 − 3e-5). A silent loss fails either way. When the power stays,
    the beam is where geometry puts the tilted bundle's chief: θ·(L0 + s·(1 − L0/f)), L0 = 30 mm from the source plane
    to the lens (40 µm = f·θ at the focus; measured within 0.2 %)."""
    f_mm, sin_x = 100.0, 4e-4
    cache = _cache(_paraxial(f_mm, 150.0), glass, PlaneWaveSource(WL_UM, 10.0))
    lead = -cache.plane.s_mm
    tilted = _tilted(_disc_input(cache.plane, 5.0), sin_x)
    for s in (100.0, 120.0):
        out = cache.replay(tilted, s)
        ratio, codes = _lossy(cache, tilted, out)
        if ratio < 1.0 - TOL_POWER:
            assert codes, (s, ratio, cache.replay_warnings())  # never a silent loss
            continue
        inten = np.abs(out.u.astype(np.complex128)) ** 2
        x, _ = grid_coords(out.u.shape, out.dx, out.dy)
        chief = sin_x * (lead + s * (1.0 - lead / f_mm))
        assert float((inten * x).sum() / inten.sum()) == pytest.approx(chief, rel=SHIFT_TOL_REL), s


WALK_SYSTEM_F_MM = 1e4  # a weak PARAXIAL lens: the 100 mm source segment s = −100 → 0 is one plain ASM leg
WALK_TILT = 6e-3  # 1.16 rad/px on the 19.5 µm input grid (under π/2: no tilt note); walks 0.59 mm by s = −1


def test_replay_that_walks_out_of_a_frozen_asm_window_warns_nyquist(glass):
    """I5 R3b M3 (``_pop_notes``), deterministic: a 2 mm plane-wave disc build (window ±1.25 mm); the same disc tilted
    by 6e-3 walks 0.59 mm across the frozen window of the source segment, so the replay at s = −1 keeps about 88 %
    while the build's own call keeps 99.4 %. Module docstring ("Replay"): replay_warnings() holds ``nyquist`` when a
    free segment keeps less power than the build's own call (the beam left a frozen window), besides the call's own
    energy_loss."""
    cache = _cache(_paraxial(WALK_SYSTEM_F_MM, 500.0), glass, PlaneWaveSource(WL_UM, 2.0))
    assert cache.plane.s_mm == -100.0
    own = _disc_input(cache.plane, 1.0)
    build = _power(cache.at(-1.0)) / _power(own)
    tilted = _tilted(own, WALK_TILT)
    ratio, _ = _lossy(cache, tilted, cache.replay(tilted, -1.0))
    assert ratio < build - TOL_POWER  # premise: the walk-off costs power the build's own call keeps
    assert any(_is_loss_nyquist(code, text) for code, text in cache.replay_warnings()), cache.replay_warnings()


def _gaussian_field(n, d, w, cx=0.0):
    x, y = grid_coords((n, n), d, d)
    u = np.exp(-((x - cx) ** 2 + y * y) / (w * w)).astype(np.complex64)
    return Field(u, d, d, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)


def test_putting_a_replay_back_on_the_build_grid_warns_when_the_crop_drops_power():
    """I5 R3b M3 (``_onto``): a replayed section on a wider window at the build's pitch is cropped (centred, same
    pitch) to the build's grid; when the crop drops more than ENERGY_LOSS_WARN_REL of its power (a Gaussian of
    w = 0.4 mm cropped to ±0.32 mm loses ~ 10 %) the replay notes ``nyquist``."""
    d = 0.01
    ref, wide = _gaussian_field(64, d, 0.2), _gaussian_field(128, d, 0.4)
    notes = []
    out = pl._onto(wide, ref, notes, "s = 0 mm")
    assert (out.u.shape, out.dx, out.dy) == (ref.u.shape, ref.dx, ref.dy)
    assert 1.0 - _power(out) / _power(wide) > TOL_POWER  # premise: the crop drops power
    assert len(notes) == 1 and _is_loss_nyquist(*notes[0]), notes


def test_putting_a_replay_back_on_the_build_grid_is_silent_when_the_crop_keeps_power():
    """The ``_onto`` crop of a section whose power lies inside the build's window (w = 0.08 mm on ±0.32 mm) adds no
    note: the zero tail is dropped, nothing else."""
    d = 0.01
    ref, wide = _gaussian_field(64, d, 0.2), _gaussian_field(128, d, 0.08)
    notes = []
    out = pl._onto(wide, ref, notes, "s = 0 mm")
    assert _power(out) == pytest.approx(_power(wide), rel=1e-6)
    assert notes == []


def test_replay_freezes_the_debye_criterion_of_the_build_anchor(la1131, glass):
    """I5 R3b M3 (``_Segment.frozen``): a C1 TEM00 build (w = 1 mm, waist on SURF 1) through LA1131 has its image-side
    route estimated, not bound (a well-corrected element); past the range end at the BFL (s = 51.6) the build's
    anchor gives a Debye criterion above DEBYE_THRESHOLD_RAD. A replay of a narrower TEM00 (w = 0.5 mm) would estimate
    its own (16× smaller support⁴, below the threshold) and take another route; the frozen call carries the build's.
    (Structural: both routes are physical, they differ in legs and output grid, not in a field quantity.)"""
    source = LaserSource(WL_UM, (1.0, 1.0), 0.0, (1.0, 1.0))
    plane = pl.WavePipeline(la1131, glass, source, GRID, "ray").input_plane()
    cache = _cache(la1131, glass, source, input_field=_tem00_input(plane, 1.0, 0.0))
    seg = cache.chain[-1]
    assert isinstance(seg, pl._Segment) and seg.prop.debye_rad is None  # premise: the route is estimated
    d = seg.path(51.6) - seg.origin_d
    build = debye_estimate_rad(*seg.start, d)
    assert build is not None and build > DEBYE_THRESHOLD_RAD
    narrow = cache.replay(_tem00_input(plane, 0.5, 0.0)[0], seg.lo)
    own = debye_estimate_rad(narrow, seg.start[1], d)
    assert own is not None and own < DEBYE_THRESHOLD_RAD  # premise: the replay input alone would route otherwise
    assert seg.frozen(seg.start, d).debye_rad == build


# --- M4: cumulative replay loss -------------------------------------------------------------------------------------

HG_W_MM, HG_WAIST_S = 0.3, -200.0  # C1 TEM00 build: waist 200 mm before an f = 100 PARAXIAL lens (window ±3 w)


def _hg_input(plane, tem00, m):
    """HG_m0 of the TEM00 ``tem00`` (same q on the input plane): the TEM00 times H_m(√2·x/w(s))."""
    x, _ = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    z_r = math.pi * HG_W_MM * HG_W_MM / (WL_UM * 1e-3)
    w_s = HG_W_MM * math.hypot(1.0, (plane.s_mm - HG_WAIST_S) / z_r)
    coef = np.zeros(m + 1)
    coef[m] = 1.0
    return dataclasses.replace(tem00, u=(tem00.u * hermval(math.sqrt(2.0) * x / w_s, coef)).astype(np.complex64))


@pytest.mark.parametrize(
    ("m", "s"), [(5, 100.0), (6, 0.0), (6, 150.0)], ids=["hg50_focus", "hg60_after_lens", "hg60_last_plane"]
)
def test_replay_of_a_higher_order_mode_keeps_its_power_or_warns(glass, m, s):
    """I5 R3b M4 (red until lane pilot-m2's fix): GSM's use of C2. A C1 build of a TEM00 (w = 0.3 mm, waist 200 mm
    before an f = 100 mm PARAXIAL lens) replayed with HG_m0 of the same q (the sampled mode keeps ≥ 99.6 % of its
    power on the input window). Nothing in the system clips, so just after the lens, at the focus and at the last
    plane the replay keeps 1 − tol_rel_power of the input power or warns a power loss. Today the frozen windows and the
    operator-input crop (``_OpStep.prepare``) each drop less than ENERGY_LOSS_WARN_REL, silently: HG50 keeps 0.990 at
    s = 100 (its own C1 build 0.998), HG60 0.973 after the lens and 0.963 at s = 150. Lane pilot-m2 at 5090806 keeps
    0.992 for HG50 but HG60 still loses 2.7 % with only sampling and pitch nyquists."""
    system, source = _paraxial(100.0, 150.0), LaserSource(WL_UM, (HG_W_MM, HG_W_MM), HG_WAIST_S, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, GRID, "ray").input_plane()
    tem00 = _tem00_input(plane, HG_W_MM, HG_WAIST_S)
    cache = _cache(system, glass, source, input_field=tem00)
    mode = _hg_input(plane, tem00[0], m)
    ratio, warned = _lossy(cache, mode, cache.replay(mode, s))
    assert ratio >= 1.0 - TOL_POWER or warned, (ratio, cache.replay_warnings())


# --- M2 / P3 past the focus (a defect beyond the review) ------------------------------------------------------------


def test_routed_la1131_radius_matches_a_traced_ray_fan_past_the_focus(la1131, glass, routed_la1131):
    """P3 accuracy past the focus (red: a defect beyond I5 R3b). At the BFL, 5 mm and 20 mm past it the routed beam's
    second-moment radius must equal the ray fan's within [ac08].tol_rel. Today it is 17 %, 4.7 % and 3.3 % small while
    the power stays (0.9999): these planes come from the waist anchor (s = 48.94, plane, 1.46 µm) through ASM to 51.04,
    then a concentric leg about the routing pilot's sphere whose residual steps 2.84 rad/px (its own nyquist warning),
    which folds the aberrated rim light. The same build is within 0.6 % up to s = 48; with the routing off the paraxial
    2048² build is within 1.1 % at the BFL but ×17 too wide past it (and loses 1.3 %)."""
    bfl = LA1131_EXIT_S + LA1131_BFL_MM
    planes = (bfl, bfl + 5.0, bfl + 20.0)
    errors = _radius_errors(routed_la1131, _ray_fan_radii(la1131, glass, P3_W_MM, 2, planes), planes)
    assert max(abs(e) for pair in errors.values() for e in pair) <= TOL_RADIUS, errors
