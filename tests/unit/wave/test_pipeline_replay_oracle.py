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
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface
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


def _hg_input(plane, tem00, m, w=HG_W_MM, waist_s=HG_WAIST_S):
    """HG_m0 of the TEM00 ``tem00`` (waist ``w`` at ``waist_s``; same q on the input plane): the TEM00 times
    H_m(√2·x/w(s))."""
    x, _ = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    z_r = math.pi * w * w / (WL_UM * 1e-3)
    w_s = w * math.hypot(1.0, (plane.s_mm - waist_s) / z_r)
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


# --- R3c F3: the new M4 power notes, each on a case where only that mechanism loses power ----------------------------


def _op_step(shape):
    """A frozen operator step that only re-windows its input (no re-reference, refinement or post reference)."""
    return pl._OpStep(0.0, None, None, shape, 0, None)


def test_operator_input_crop_that_drops_power_warns_a_power_nyquist():
    """R3b M4 (``_OpStep.prepare``): a replay field wider than the build's operator window (same pitch) is cropped to
    it; a Gaussian of w = 0.4 mm cropped from 128² to 64² of 10 µm loses ~ 10 %: one power nyquist."""
    wide, notes = _gaussian_field(128, 0.01, 0.4), []
    out = _op_step((64, 64)).prepare(wide, notes)
    assert out.u.shape == (64, 64)
    assert 1.0 - _power(out) / _power(wide) > TOL_POWER  # premise: the crop costs power
    assert len(notes) == 1 and _is_loss_nyquist(*notes[0]), notes


def test_operator_input_crop_of_zero_padding_is_silent():
    """The same crop of a Gaussian inside the window (w = 0.08 mm on ±0.32 mm) keeps the power and adds no note."""
    wide, notes = _gaussian_field(128, 0.01, 0.08), []
    out = _op_step((64, 64)).prepare(wide, notes)
    assert _power(out) == pytest.approx(_power(wide), rel=1e-6)
    assert notes == []


def _no_step_loss_notes(res, f_in, ref_in, ref_out, notes):
    """``_pop_notes`` with every per-step power report removed (the segment's energy_loss and the frozen-window
    nyquist): only the replay's cumulative check can still see a loss."""
    notes.extend(w for w in res.warnings if w[0] != "energy_loss")


def test_cumulative_check_reports_a_replay_loss_that_no_step_reports(glass, monkeypatch):
    """R3b M4 (end-of-replay accounting): the ASM walk-off replay (keeps ~ 88 % at s = −1, the build 99.4 %) with the
    per-step reports switched off (as when each step stays under ENERGY_LOSS_WARN_REL) still warns a power loss: the
    replay compares P_out/P_in with the build's P(at(s))/P(source) and warns energy_loss."""
    cache = _cache(_paraxial(WALK_SYSTEM_F_MM, 500.0), glass, PlaneWaveSource(WL_UM, 2.0))
    own = _disc_input(cache.plane, 1.0)
    build = _power(cache.at(-1.0)) / _power(own)
    tilted = _tilted(own, WALK_TILT)
    monkeypatch.setattr(pl, "_pop_notes", _no_step_loss_notes)
    ratio, warned = _lossy(cache, tilted, cache.replay(tilted, -1.0))
    assert ratio < build - TOL_POWER  # premise: the replay loses power beyond the build
    assert any(code == "energy_loss" for code, _ in warned), cache.replay_warnings()


# --- R3c F5: M1 in the unsafe direction (wider-band inputs onto a fresnel2-route build) -------------------------------

M1_W, M1_WAIST_S, M1_F = 1.0, -10.0, 100.0  # C1 TEM00 build through f = 100 PARAXIAL: fresnel2 into the focus
M1_PLANES = (50.0, 95.0, 100.0, 140.0)


@pytest.fixture(scope="module")
def fresnel2_build(glass):
    system, source = _paraxial(M1_F, 150.0), LaserSource(WL_UM, (M1_W, M1_W), M1_WAIST_S, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, GRID, "ray").input_plane()
    tem00 = _tem00_input(plane, M1_W, M1_WAIST_S)
    return _cache(system, glass, source, input_field=tem00), plane, tem00[0]


def _gauss_w(w0, s):
    """Analytic 1/e² radius at ``s`` of a TEM00 with waist ``w0`` at M1_WAIST_S through the f = M1_F thin lens at
    s = 0 (q law: q → q + d, 1/q → 1/q − 1/f)."""
    wl_mm = WL_UM * 1e-3
    q = complex(-M1_WAIST_S, math.pi * w0 * w0 / wl_mm)
    q = 1.0 / (1.0 / q - 1.0 / M1_F) + s
    return math.sqrt(-wl_mm / (math.pi * (1.0 / q).imag))


def _m1_case(name, plane, tem00):
    """(input field, analytic (w_x, w_y) at s, tilt): HG_m0 has w_x = √(2m+1)·w (D4σ), same q."""
    if name == "narrower_tem00":
        return _tem00_input(plane, 0.5 * M1_W, M1_WAIST_S)[0], lambda s: (_gauss_w(0.5 * M1_W, s),) * 2, 0.0
    if name == "tilt_1e-3":
        return _tilted(tem00, 1e-3), lambda s: (_gauss_w(M1_W, s),) * 2, 1e-3
    m = int(name[2])
    mode = _hg_input(plane, tem00, m, M1_W, M1_WAIST_S)
    return mode, lambda s: (math.sqrt(2 * m + 1) * _gauss_w(M1_W, s), _gauss_w(M1_W, s)), 0.0


@pytest.mark.parametrize("name", ["narrower_tem00", "tilt_1e-3", "hg20", "hg50"])
def test_wider_band_replay_lands_on_the_build_grid_or_warns_and_is_right_when_silent(fresnel2_build, name):
    """R3c F5: M1's unsafe direction. Onto a C1 TEM00 build (w = 1 mm) whose focus segment is fresnel2, replay inputs
    with a wider band than the build's: a narrower TEM00 (w = 0.5), a 1e-3 tilt, HG20 and HG50. On every plane (before,
    near, at and past the focus) the replay either lands on at(s)'s grid or notes nyquist, either keeps 1 − tol_rel_power
    of its power or warns a power loss, and when it warns no power loss it is right: second-moment radii within
    [ac08].tol_rel of the analytic Gaussian/Hermite-Gauss beam and the centroid on the tilted chief θ·(L0 + s(1 − L0/f))
    (int/i5 1691bc1: every case lands on another pitch with a nyquist, HG50 loses ~ 47 % warned, the rest within 1 %)."""
    cache, plane, tem00 = fresnel2_build
    field_in, radii, tilt = _m1_case(name, plane, tem00)
    lead = -plane.s_mm
    for s in M1_PLANES:
        out, ref = cache.replay(field_in, s), cache.at(s)
        warnings = cache.replay_warnings()
        same = (out.u.shape, out.dx, out.dy) == (ref.u.shape, ref.dx, ref.dy)
        assert same or any(code in ("nyquist", "grid_promoted") for code, _ in warnings), (s, out.dx, ref.dx, warnings)
        ratio, warned = _lossy(cache, field_in, out)
        assert ratio >= 1.0 - TOL_POWER or warned, (s, ratio, warnings)
        if warned:
            continue
        inten = np.abs(out.u.astype(np.complex128)) ** 2
        (wx, wy), (ex, ey) = second_moment_radii(inten, out.dx, out.dy), radii(s)
        assert abs(wx / ex - 1.0) <= TOL_RADIUS and abs(wy / ey - 1.0) <= TOL_RADIUS, (s, wx, ex, wy, ey)
        x, _ = grid_coords(out.u.shape, out.dx, out.dy)
        chief = tilt * (lead + s * (1.0 - lead / M1_F))
        centroid = float((inten * x).sum() / inten.sum())
        assert abs(centroid - chief) <= SHIFT_TOL_REL * max(abs(chief), ex), (s, centroid, chief)


# --- R3c F4: one physical loss, one power warning --------------------------------------------------------------------


def _single_loss_case(name, glass):
    """(cache, replay input, s) of a replay that loses power at exactly one place."""
    if name == "asm_walk_off":  # the frozen source-segment ASM window, s = −1 (keeps ~ 88 %)
        cache = _cache(_paraxial(WALK_SYSTEM_F_MM, 500.0), glass, PlaneWaveSource(WL_UM, 2.0))
        return cache, _tilted(_disc_input(cache.plane, 1.0), WALK_TILT), -1.0
    system, source = _paraxial(100.0, 150.0), LaserSource(WL_UM, (HG_W_MM, HG_W_MM), HG_WAIST_S, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, GRID, "ray").input_plane()
    tem00 = _tem00_input(plane, HG_W_MM, HG_WAIST_S)
    cache = _cache(system, glass, source, input_field=tem00)
    return cache, _hg_input(plane, tem00[0], 6), 0.0  # HG60: the source segment's window, just after the lens (~ 97 %)


@pytest.mark.parametrize("name", ["asm_walk_off", "hg60_source_window"])
def test_one_physical_replay_loss_is_reported_once(glass, name):
    """I5 R3c F4 (red until the replay de-duplicates its loss reports): a replay that loses power in one place (one
    frozen window of one free segment) reports it with exactly one power warning, not once per accounting layer.
    int/i5 1691bc1 gives four for the same loss: the leg's and the segment's energy_loss (pop4), the frozen-window
    nyquist (_pop_notes) and the cumulative energy_loss."""
    cache, field_in, s = _single_loss_case(name, glass)
    ratio, warned = _lossy(cache, field_in, cache.replay(field_in, s))
    assert ratio < 1.0 - TOL_POWER  # premise: the loss is above the warning threshold
    assert len(warned) == 1, warned


# --- V3c: the cumulative check on a natural replay whose every step stays under the threshold ------------------------

RELAY_W, RELAY_L = 0.3, 60.0  # C1 TEM00 (w 0.3 mm, waist on the input plane s = −60) through three f = 1e5 lenses
SPOT_PX, SPOT_POWER = 1.5, 0.03  # a 21 µm spot carrying 3 % of the replay's power, diffracting at ~ 10 mrad


def _relay_build(glass):
    surfaces = [make_surface(0, thickness=math.inf)]
    surfaces += [paraxial_surface(k, 1e5, RELAY_L) for k in (1, 2, 3)]
    system = build_system([*surfaces, make_surface(4)], wavelengths_um=(WL_UM,))
    source = LaserSource(WL_UM, (RELAY_W, RELAY_W), -RELAY_L, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, GRID, "ray").input_plane()
    tem00 = _tem00_input(plane, RELAY_W, -RELAY_L)
    return _cache(system, glass, source, input_field=tem00), plane, tem00[0]


def _with_spot(plane, tem00):
    """The TEM00 plus a centred Gaussian spot (1/e radius SPOT_PX pixels) holding SPOT_POWER of the sum."""
    x, y = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    w = SPOT_PX * plane.dx_mm
    spot = np.exp(-(x * x + y * y) / (w * w))
    p_tem, p_spot = float((np.abs(tem00.u) ** 2).sum()), float((spot**2).sum())
    amp = math.sqrt(SPOT_POWER / (1.0 - SPOT_POWER) * p_tem / p_spot)
    return _plane_field(plane, tem00.u + amp * spot)


@pytest.mark.parametrize("s", [2.0 * RELAY_L, 3.0 * RELAY_L - 1.0])
def test_cumulative_check_reports_sub_threshold_losses_that_add_up(glass, s):
    """I5 V3c (the gate item; R3b M4): a lossless C1 TEM00 build (P(at(s)) = P(source) on every plane) through three
    weak lenses, its frozen ASM windows ±0.9 mm, replayed with the same beam plus a 21 µm spot that diffracts out of
    them a little in every segment: 0.63 %, 0.82 % and 0.51 % in the segments s = 0…60, 60…120, 120…180 (each under
    ENERGY_LOSS_WARN_REL, so no leg, segment, window or crop note fires), 1.4 % by s = 120 and 1.9 % by s = 179. Only
    the end-of-replay accounting sees that: the replay carries the cumulative energy_loss ("누적 전력 손실"). The
    losses are below the threshold one by one, so the note stays after F4's "only what is not already reported"."""
    cache, plane, tem00 = _relay_build(glass)
    field_in = _with_spot(plane, tem00)
    ratio, _ = _lossy(cache, field_in, cache.replay(field_in, s))
    build = _power(cache.at(s)) / cache._power
    assert ratio < build - TOL_POWER  # premise: the replay loses more than the threshold beyond the build
    cumulative = [text for code, text in cache.replay_warnings() if code == "energy_loss" and "누적 전력 손실" in text]
    assert len(cumulative) == 1, cache.replay_warnings()


# --- build side: sub-threshold segment losses that add up in at(s) ---------------------------------------------------


def test_build_section_keeps_the_source_power_or_warns_after_sub_threshold_losses(glass):
    """Red (build-side M4, found by this lane): a 2 mm plane-wave disc (window ±1.25 mm) through two f = 1e4 PARAXIAL
    lenses at s = 0 and s = 100; nothing clips. Each 100 mm segment loses ~ 0.65 % of the disc's edge diffraction past
    its window (under ENERGY_LOSS_WARN_REL, so no energy reroute and no warning), and at(100) keeps 0.9869 of the source
    power with no energy_loss in warnings_at(100). The section must keep 1 − ENERGY_LOSS_WARN_REL (= [ac10].
    tol_rel_power, the contract's warning threshold) of the source power or carry a power warning."""
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, WALK_SYSTEM_F_MM, 100.0),
            paraxial_surface(2, WALK_SYSTEM_F_MM, 400.0),
            make_surface(3),
        ],
        wavelengths_um=(WL_UM,),
    )
    cache = _cache(system, glass, PlaneWaveSource(WL_UM, 2.0))
    assert cache.plane.s_mm == -100.0
    kept = _power(cache.at(100.0)) / cache._power
    warned = [w for w in cache.warnings_at(100.0) if w[0] == "energy_loss" or _is_loss_nyquist(*w)]
    assert kept >= 1.0 - TOL_POWER or warned, (kept, cache.warnings_at(100.0))


# --- R3d N4: a band ray that misses an aperture surface counts as clipping --------------------------------------------


def test_a_band_ray_that_misses_the_stop_counts_as_clipping(glass):
    """I5 R3d N4 (R3c F7 "a miss counts as clipping"): a C1 TEM00 (w = 1 mm) through an f = 100 PARAXIAL lens onto an
    r = 5 mm stop 50 mm behind it. Every band ray lands well inside the stop (premise: the stop does not clip), so the
    only thing that can make it clip is one band ray made non-finite on the stop: it is not known to pass, so it clips.
    (The F-mask test's m = −2 stop clips the band anyway, so it cannot see this rule.)"""
    stop = (Aperture("circ", 0.0, 5.0, 5.0, 0.0, 0.0, False),)
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 100.0, 50.0),
            make_surface(2, thickness=100.0, apertures=stop, semi_diameter=5.0),
            make_surface(3),
        ],
        wavelengths_um=(WL_UM,),
    )
    source = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    field, pilot = _tem00_input(pl.WavePipeline(system, glass, source, GRID, "ray").input_plane(), 1.0, -10.0)
    build = pl._Build(pl.WavePipeline(system, glass, source, GRID, "ray", input_field=(field, pilot)), None, False)
    build._prepare()
    build._source_band(field, pilot, 1)
    assert not build._band_clips(2)  # premise: the band clears the stop
    res, start = build.env_band
    missed = res.pos.copy()
    missed[2, 0] = np.nan  # one band ray misses surface 2 (row 2 of a trace started on surface 1)
    build.env_band = (dataclasses.replace(res, pos=missed), start)
    assert build._band_clips(2)


# --- R3d N7: the fresnel2 band fit on the y axis, and its fallback note -----------------------------------------------


def test_y_tilted_replay_runs_fresnel2_on_its_own_grid_with_the_fallback_note(glass, fresnel2_build):
    """I5 R3d N7 (R3c F1): a 1e-3 tilt along y on the fresnel2-route C1 TEM00 build widens the input band on y only. The
    band fit must check y too: past the waist (s = 100, 140) the replay runs fresnel2 on its own grid (the pitch of an
    own build of the same input, wider on y than the build's) and says so with a note tagged with its fresnel2 leg that
    the build's sections do not carry (any kind: lane pilot-m2 is moving it from nyquist to grid_promoted, R3d N1). The
    beam keeps its power and lands on its tilted chief θ·(L0 + s(1 − L0/f)) on y. Checking x only binds the build's
    narrow waist grid and keeps 0.3 %."""
    cache, plane, tem00 = fresnel2_build
    _, y = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    sin_y = 1e-3
    tilted = dataclasses.replace(tem00, u=(tem00.u * np.exp(-1j * tem00.k0_per_mm * sin_y * y)).astype(np.complex64))
    source = LaserSource(WL_UM, (M1_W, M1_W), M1_WAIST_S, (1.0, 1.0))
    own = _cache(_paraxial(M1_F, 150.0), glass, source, input_field=(tilted, _tem00_input(plane, M1_W, M1_WAIST_S)[1]))
    lead = -plane.s_mm
    for s in (100.0, 140.0):
        out, ref, own_s = cache.replay(tilted, s), cache.at(s), own.at(s)
        build_texts = {text for _, text in cache.warnings_at(s)}
        notes = [text for _, text in cache.replay_warnings() if "[fresnel2 " in text and text not in build_texts]
        assert notes, (s, cache.replay_warnings())
        assert (out.dx, out.dy) == (own_s.dx, own_s.dy) and out.dy != ref.dy, (s, out.dx, out.dy, ref.dy)
        assert _power(out) / _power(tilted) >= 1.0 - TOL_POWER, s
        inten = np.abs(out.u.astype(np.complex128)) ** 2
        _, yy = grid_coords(out.u.shape, out.dx, out.dy)
        chief = sin_y * (lead + s * (1.0 - lead / M1_F))
        assert float((inten * yy).sum() / inten.sum()) == pytest.approx(chief, rel=SHIFT_TOL_REL), s


# --- R3d N9: the build-side ledger ------------------------------------------------------------------------------------

RELAY_GRID = GridSpec(n=128, preview_n=64, n_max=128)  # no window doubling: a segment that loses > 1 % warns


@pytest.fixture(scope="module")
def warned_relay(glass):
    """A 2 mm plane-wave disc (window ±1.25 mm) through f = 1e4 PARAXIAL lenses at s = 0, 100 and 200 (image 900, so
    the source plane is s = −180): the 180 mm source segment loses 1.3 % (warned energy_loss), the next two 100 mm
    segments 0.71 % and 0.60 % (each under the threshold, not warned)."""
    surfaces = [make_surface(0, thickness=math.inf)]
    surfaces += [paraxial_surface(k, WALK_SYSTEM_F_MM, t) for k, t in ((1, 100.0), (2, 100.0), (3, 700.0))]
    system = build_system([*surfaces, make_surface(4)], wavelengths_um=(WL_UM,))
    cache = _cache(system, glass, PlaneWaveSource(WL_UM, 2.0), grid=RELAY_GRID)
    assert cache.plane.s_mm == -180.0
    return cache


@pytest.mark.parametrize("s", [199.0, 250.0])
def test_build_ledger_stays_silent_after_an_earlier_reported_loss(warned_relay, s):
    """I5 R3d N9 (a), current behaviour by design: one physical loss, one warning. The source segment's 1.3 % is
    reported (its energy_loss applies from there on); the unwarned losses after it add up past the threshold (to 1.3 %
    by s = 199 and 1.7 % by s = 250 against the section after the first lens), and the build's cumulative note does not
    fire on top: a section that already carries an energy_loss gets no second one."""
    cache = warned_relay
    after_first = _power(cache.at(0.0))
    assert _power(cache.at(s)) / after_first < 1.0 - TOL_POWER  # premise: the later unwarned losses add up
    losses = [text for code, text in cache.warnings_at(s) if code == "energy_loss"]
    assert len(losses) == 1 and "누적" not in losses[0], losses


LEDGER_TOL_REL = 1e-6  # numerics only: the ledger's products against power sums of the stored float32 fields


def _segments(cache):
    return [p for p in cache._pieces if isinstance(p, pl._Segment)]


def _la1131_c1(glass, system, w):
    source = LaserSource(WL_UM, (w, w), 0.0, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, GRID, "ray").input_plane()
    return _cache(system, glass, source, input_field=_tem00_input(plane, w, 0.0))


def test_build_ledger_counts_an_aperture_free_operators_numeric_loss(la1131, glass):
    """I5 R3d N9 (b): LA1131 with its apertures removed, a w = 16 mm TEM00: a2 drops the rim rays that miss the
    curved surface (r > 25.75 mm), 0.64 % of the power, unwarned. With every step unwarned and nothing clipping, the
    ledger at the image-side segment is the power the build actually kept from the source to it."""
    bare = build_system([dataclasses.replace(s, apertures=()) for s in la1131.surfaces], wavelengths_um=(WL_UM,))
    cache = _la1131_c1(glass, bare, 16.0)
    first, last = _segments(cache)[0], _segments(cache)[-1]
    assert _power(last.start[0]) / _power(first.end[0]) < 1.0 - 1e-3  # premise: the operator loses power
    assert last.kept_before == pytest.approx(_power(last.start[0]) / cache._power, rel=LEDGER_TOL_REL)


def test_build_ledger_takes_an_apertured_operators_numeric_share(la1131, glass):
    """I5 R3d N9 (b), closed by contract v1.12 (W6 perf-cache): LA1131 (r = 12.7 mm apertures on both faces) at
    w = 8 mm; a2 drops 0.65 % at the apertures. That physical clipping never enters the ledger (D20), but the operator's
    numeric share does: its ``map_energy_ratio`` (the map's power ratio with the apertures excluded, 1 − 2.3e-7 here),
    read from the operator's own diagnostics. The ledger at the image-side segment is the source segment's ratio times
    that share; the share is far below LEDGER_TOL_REL, so the product is checked to round-off."""
    cache = _la1131_c1(glass, la1131, 8.0)
    first, last = _segments(cache)[0], _segments(cache)[-1]
    assert _power(last.start[0]) / _power(first.end[0]) < 1.0 - 1e-3  # premise: the operator loses power
    step = next(s for s in cache.chain if isinstance(s, pl._OpStep))
    share = float(step.call(step.prepare(first.end[0]), step.pilot).diagnostics["map_energy_ratio"])
    assert share < 1.0  # premise: a numeric share to take
    source_ratio = pl._power(first.end[0]) / pl._power(first.start[0])
    assert last.kept_before / source_ratio == pytest.approx(share, abs=1e-12)


# --- R3d N10: one loss inside a bound ASM window, one power warning ---------------------------------------------------


def test_a_loss_inside_a_bound_asm_window_is_reported_once(glass):
    """I5 R3d N10 (red until _pop_notes' loss branch also takes the call's power nyquist): a C1 TEM00 (w 0.05 mm, waist
    on the input plane s = −10; GRID n 128 = n_max) whose source ASM leg the build coarsened ×8 (bound window 20² of
    18.75 µm). A narrower TEM00 (w 0.015 mm) replayed to s = −1 loses its band beyond the coarse Nyquist in that one
    window (keeps 0.972): one physical loss, one power warning. int/i5 33432f9 gives two: pop4's "[asm] replay: 고정
    ASM 창 밖 전력" nyquist and _pop_notes' "고정 격자 창 밖으로 전력 손실"."""
    grid = GridSpec(n=128, preview_n=64, n_max=128)
    system, source = _paraxial(1e4, 10.0), LaserSource(WL_UM, (0.05, 0.05), -10.0, (1.0, 1.0))
    plane = pl.WavePipeline(system, glass, source, grid, "ray").input_plane()
    cache = _cache(system, glass, source, grid=grid, input_field=_tem00_input(plane, 0.05, -10.0))
    narrow = _tem00_input(plane, 0.015, -10.0)[0]
    ratio, warned = _lossy(cache, narrow, cache.replay(narrow, -1.0))
    assert ratio < 1.0 - TOL_POWER  # premise: a loss above the threshold
    assert len(warned) == 1, warned


# --- V3d blocker 1: the kind of the target-plane pitch note (_onto, R3d N1) -------------------------------------------


def _onto_pitch_notes(cache, s):
    """The replay's target-plane pitch notes (``_onto``: "replay s = … mm: 격자 간격 …"), as (code, text)."""
    head = f"replay s = {s:.6g} mm: 격자 간격"
    return [(code, text) for code, text in cache.replay_warnings() if text.startswith(head)]


def test_target_plane_pitch_note_is_grid_promoted_when_finer_and_nyquist_otherwise(fresnel2_build):
    """I5 V3d blocker 1 (R3d N1, contract C3: consumers resample a finer grid): a replay that lands on its own grid at the
    target plane notes it as ``grid_promoted`` when that grid is at least as fine as the build's on both axes, and as
    ``nyquist`` when it is coarser on any axis. On the fresnel2-route C1 TEM00 build (w = 1 mm):
    - a narrower TEM00 (w = 0.5) at s = 140 lands finer on both axes (80.3 vs 87.1 µm): grid_promoted, and no nyquist;
    - the same at s = 100 lands coarser on both (1.024 vs 0.944 µm): nyquist;
    - a 1e-3 y tilt at s = 100 keeps x (0.944 µm) and lands coarser on y (1.82 µm): nyquist (one finer-or-equal axis
      does not make the grid finer)."""
    cache, plane, tem00 = fresnel2_build
    narrow = _tem00_input(plane, 0.5 * M1_W, M1_WAIST_S)[0]
    _, y = grid_coords(plane.shape, plane.dx_mm, plane.dy_mm)
    y_tilted = dataclasses.replace(tem00, u=(tem00.u * np.exp(-1j * tem00.k0_per_mm * 1e-3 * y)).astype(np.complex64))
    for field_in, s, finer, code in (
        (narrow, 140.0, True, "grid_promoted"),
        (narrow, 100.0, False, "nyquist"),
        (y_tilted, 100.0, False, "nyquist"),
    ):
        out, ref = cache.replay(field_in, s), cache.at(s)
        assert (out.dx <= ref.dx and out.dy <= ref.dy) == finer and (out.dx, out.dy) != (ref.dx, ref.dy), (s, out.dx)
        notes = _onto_pitch_notes(cache, s)
        assert [c for c, _ in notes] == [code], (s, notes)
        if finer:
            assert not any(c == "nyquist" for c, _ in cache.replay_warnings()), (s, cache.replay_warnings())
