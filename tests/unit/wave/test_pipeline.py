"""Wave pipeline and field cache (wave/pipeline.py): operator routing, D19 labels, windows, reroutes, cache."""

import dataclasses
import math
import sys
import tomllib
import types
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.source_imaging_types import LaserSource, LedSource, PlaneWaveSource, PointSource, Spectrum
from optray.contracts.wave_types import (
    Field,
    FieldCache,
    GridSpec,
    InputFieldPipeline,
    InputPlane,
    PropResult,
    ReplayableFieldCache,
    pilot_from_waist,
)
from optray.contracts.wave_types import WavePipeline as WavePipelineProtocol
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface
from optray.geometry.frames import surface_frames, vertex_s_mm
from optray.glass.catalog import default_glass_provider
from optray.paraxial.parabasal import parabasal_matrices, tangent_bases
from optray.wave import pipeline as pl
from optray.wave.metrics import second_moment_radius
from optray.wave.propagators.pop4 import Pop4
from optray.wave.surface_op import inverse_aim, thin

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"
GRID = GridSpec(n=128, preview_n=64, n_max=512)  # small grids keep the unit tests fast
WL_UM = 0.6328
# numerics-only tolerances (no AC key)
FOCUS_TOL_REL = 0.02  # Gaussian waist vs λf/(πw) on the 128² test grid
POWER_TOL_REL = 1e-3  # lossless pipeline (no aperture reached), float32 fields
FRAME_TOL = 1e-9  # frame origins and axes vs the traced chief ray
LABEL_TOL_MM = 1e-9


@pytest.fixture(scope="module")
def glass():
    return default_glass_provider()


def _load(part):
    result = pl._resolve("load_zmx")(DATA / f"{part}.zmx")
    assert result.ok, result.message
    return result.system


def _laser(w=1.0, waist_s=0.0):
    return LaserSource(WL_UM, (w, w), waist_s, (1.0, 1.0))


def _paraxial(f_mm, length_mm, aperture=None):
    kw = {} if aperture is None else {"aperture_radius_mm": aperture}
    return build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, f_mm, length_mm, **kw), make_surface(2)],
        wavelengths_um=(WL_UM,),
    )


def _power(field):
    return float(np.sum(np.abs(field.u.astype(np.complex128)) ** 2)) * field.dx * field.dy


def _cache(system, glass, source, model="ray", grid=GRID, preview=False, **kw):
    return pl.WavePipeline(system, glass, source, grid, model, **kw).build_cache(preview=preview)


@pytest.fixture(scope="module")
def la1131():
    return _load("LA1131")


@pytest.fixture(scope="module")
def la1131_ray(la1131, glass):
    return _cache(la1131, glass, _laser(1.0))


def _fake_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# --- contract and entry points ----------------------------------------------------------------------


def test_entrypoint_resolves_to_the_pipeline_and_the_cache_is_a_field_cache(la1131, glass):
    module, attr = ENTRYPOINTS["wave_pipeline"].split(":")
    assert (module, attr) == (pl.__name__, "WavePipeline")
    pipe = pl.WavePipeline(la1131, glass, _laser(), GRID)
    assert isinstance(pipe, WavePipelineProtocol)
    cache = pipe.build_cache(preview=True)
    assert isinstance(cache, FieldCache)
    assert cache.is_preview and cache.at(0.0).u.shape[1] >= GRID.preview_n


def test_led_sources_and_unknown_models_are_rejected(la1131, glass):
    led = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 50.0)
    with pytest.raises(ValueError, match="LED"):
        pl.WavePipeline(la1131, glass, led, GRID)
    with pytest.raises(ValueError, match="surface_model"):
        pl.WavePipeline(la1131, glass, _laser(), GRID, "exact")  # type: ignore[arg-type]


def test_cancelled_build_raises(la1131, glass):
    class Cancelled:
        def is_cancelled(self):
            return True

    with pytest.raises(CancelledError):
        pl.WavePipeline(la1131, glass, _laser(), GRID).build_cache(Cancelled())


# --- s range and labels (D19) -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "start"),
    [(_laser(1.0, 0.0), -10.0), (_laser(1.0, -50.0), -50.0), (PlaneWaveSource(WL_UM, 4.0), None)],
    ids=["laser_waist_at_vertex", "laser_waist_upstream", "plane_wave"],
)
def test_s_range_follows_the_side_view_source_rule(la1131, glass, source, start):
    vs = vertex_s_mm(la1131)
    expected = min(-0.2 * vs[-1], -10.0) if start is None else start
    assert _cache(la1131, glass, source, "thin", preview=True).s_range() == pytest.approx((expected, vs[-1]))


def test_field_at_a_surface_label_is_the_field_after_that_surface(la1131_ray):
    n_glass = la1131_ray.at(2.67).n
    assert n_glass > 1.5
    assert la1131_ray.at(-1e-3).n == 1.0
    assert la1131_ray.at(0.0).n == pytest.approx(n_glass)  # just after S1: in the glass
    assert la1131_ray.at(5.34).n == 1.0  # just after S2: in air
    for s in (-10.0, -3.0, 0.0, 2.67, 5.34, 20.0, 49.0):
        assert la1131_ray.at(s).s_mm == pytest.approx(s, abs=LABEL_TOL_MM)


def test_off_vertex_hit_is_labelled_by_vertex_s_plus_local_z(glass):
    """MPD124: the chief meets the OAP 7.44 mm before its vertex plane; the mirror plane is vs + local z,
    which is also the unfolded chief path from the SURF 1 vertex (68.76 mm)."""
    system = _load("MPD124-M01")
    build = pl._Build(pl.WavePipeline(system, glass, LaserSource(0.55, (2.0, 2.0), 0.0, (1.0, 1.0)), GRID), None, True)
    cache = build.run()
    frames = [np.asarray(f.matrix) for f in surface_frames(system)]
    vs = vertex_s_mm(system)
    hit = build.chief.pos[2, 0]
    local_z = float((hit - frames[2][:3, 3]) @ frames[2][:3, 2])
    assert local_z == pytest.approx(-7.4395, abs=1e-3)
    assert build.labels[2] == pytest.approx(vs[2] + local_z, abs=LABEL_TOL_MM)
    assert build.labels[2] == pytest.approx(build.paths[2] - build.paths[1], abs=1e-9)  # = the chief path here
    after = cache.at(build.labels[2])
    np.testing.assert_allclose(np.asarray(after.frame.matrix)[:3, 3], hit, atol=FRAME_TOL)
    np.testing.assert_allclose(np.asarray(after.frame.matrix)[:3, 2], build.chief.dir[2, 0], atol=FRAME_TOL)
    before = cache.at(build.labels[2] - 1e-6)
    assert np.asarray(before.frame.matrix)[2, 2] == pytest.approx(1.0)  # still travelling +z before the mirror
    assert cache.s_range()[1] == pytest.approx(vs[-1])  # parent focus: label = Σ|DISZ| (D19)


def test_tilted_element_lands_on_the_hit_while_labels_stretch(la1131, glass):
    """1° COORDBRK before LA1131: the glass path (5.34/cos u′) is longer than the label gap; every hit plane
    still sits on the traced hit and carries the display label."""
    cb = make_surface(1, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, 1.0), (4, 0.0), (5, 0.0), (6, 0.0)))
    rest = [dataclasses.replace(s, index=s.index + 1) for s in la1131.surfaces[1:]]
    system = build_system([la1131.surfaces[0], cb, *rest], wavelengths_um=la1131.wavelengths_um)
    build = pl._Build(pl.WavePipeline(system, glass, _laser(), GRID), None, True)
    cache = build.run()
    chief = build.chief
    exit_label = build.labels[3]
    assert build.paths[3] - build.paths[2] > exit_label - build.labels[2] + 1e-5  # stretched gap
    field = cache.at(exit_label)
    np.testing.assert_allclose(np.asarray(field.frame.matrix)[:3, 3], chief.pos[3, 0], atol=FRAME_TOL)
    np.testing.assert_allclose(np.asarray(field.frame.matrix)[:3, 2], chief.dir[3, 0], atol=FRAME_TOL)
    assert field.s_mm == exit_label


# --- operators: models, PARAXIAL, hybrid, parabasal seed ---------------------------------------------


def test_paraxial_lens_focuses_at_plus_f_with_the_gaussian_waist(glass):
    """D18: exp(+i·k0·r²/2f) converges at +f; the waist matches λf/(πw)."""
    f_mm, w = 100.0, 1.0
    cache = _cache(_paraxial(f_mm, 2.0 * f_mm), glass, _laser(w))
    w0 = WL_UM * 1e-3 * f_mm / (math.pi * w)
    zr = math.pi * w0 * w0 / (WL_UM * 1e-3)
    radii = [second_moment_radius(cache.at(f_mm + d))[0] for d in (-zr, 0.0, zr)]
    assert int(np.argmin(radii)) == 1
    assert radii[1] == pytest.approx(w0, rel=FOCUS_TOL_REL)


def test_paraxial_segment_is_bound_to_the_fresnel_route(glass):
    """After a PARAXIAL lens pop4 takes θ_max = 0 and Debye criterion 0 (ideal parabolic phase)."""
    cache = _cache(_paraxial(50.0, 100.0, aperture=5.0), glass, PlaneWaveSource(WL_UM, 10.0))
    seg = cache._pieces[-1]
    assert (seg.prop.theta_max_rad, seg.prop.debye_rad) == (0.0, 0.0)
    assert not any(code == "fresnel_invalid" for code, _ in cache.warnings)


def test_fresnel_focus_is_sampled_with_the_focus_pitch(glass):
    """The lens window is zero-padded so the Fresnel waist pitch is ≤ w0/FOCUS_PX_PER_W0 (pilot w0)."""
    f_mm, a = 100.0, 5.0
    cache = _cache(_paraxial(f_mm, f_mm, aperture=a), glass, PlaneWaveSource(WL_UM, 2.0 * a), grid=GridSpec(n=256))
    focus = cache.at(f_mm)
    w0 = WL_UM * 1e-3 * f_mm / (math.pi * a)  # uniform-aperture pilot w = a
    assert max(focus.dx, focus.dy) <= w0 / pl.FOCUS_PX_PER_W0 * (1.0 + 1e-6)
    assert cache.at(0.0).u.shape[0] > 256  # the start window was padded


def test_thin_model_runs_one_operator_per_surface_and_glass_by_pop4(la1131, glass, monkeypatch):
    calls = []
    real = thin.build_operator

    def spy(*args, **kw):
        calls.append((args[3], kw.get("end_surface_index")))
        return real(*args, **kw)

    monkeypatch.setattr(thin, "build_operator", spy)
    cache = _cache(la1131, glass, _laser(), "thin", preview=True)
    assert calls == [(1, None), (2, None)]
    glass_seg = next(p for p in cache._pieces if isinstance(p, pl._Segment) and p.lo == 0.0)
    assert glass_seg.medium.n > 1.5 and glass_seg.medium.glass_name == "N-BK7"


def test_ray_model_calls_a2_in_element_mode_with_the_parabasal_seed(la1131, glass, monkeypatch):
    calls = []
    real = inverse_aim.build_operator

    def spy(system, glass_, chief, first, wl, **kw):
        calls.append((first, kw["end_surface_index"], kw["out_s_mm"], kw["jacobian_seed"]))
        return real(system, glass_, chief, first, wl, **kw)

    monkeypatch.setattr(inverse_aim, "build_operator", spy)
    cache = _cache(la1131, glass, _laser(), preview=True)
    assert [(c[0], c[1], c[2]) for c in calls] == [(1, 2, None)]
    seed = calls[0][3]
    assert seed is not None and seed(1).shape == (4, 4)
    cache.at(2.67)  # interior plane: the element operator to its glass gap's entry plane (S1), then the hop
    assert calls[-1][:3] == (1, 2, pytest.approx(0.0)) and calls[-1][3] is seed
    cache.at(4.0)  # the entry is kept: another plane of the same gap is one hop, no operator call
    assert len(calls) == 2


def test_seed_frames_are_the_parabasal_tangent_bases(la1131, glass):
    build = pl._Build(pl.WavePipeline(la1131, glass, _laser(), GRID), None, True)
    cache = build.run()
    field = cache._pieces[0].end[0]  # input of the S1..S2 element
    axes = np.asarray(field.frame.matrix)[:3, :2].T
    np.testing.assert_allclose(axes, tangent_bases(build.free, build.chief)[0][0], atol=FRAME_TOL)


def test_hybrid_model_resolves_its_factory_lazily(la1131, glass, monkeypatch):
    """surface_op.hybrid is another lane's: an in-test fake factory stands in for it."""
    calls = []

    def fake_build_operator(system, glass_, chief, first, wl, **kw):
        calls.append((first, kw["end_surface_index"]))
        return inverse_aim.build_operator(system, glass_, chief, first, wl, **kw)

    module, attr = ENTRYPOINTS["surface_op.hybrid"].split(":")
    _fake_module(monkeypatch, module, **{attr: fake_build_operator})
    cache = _cache(la1131, glass, _laser(), "hybrid", preview=True)
    assert set(calls) == {(1, 2)}  # the element-mode probe and the call itself
    assert _power(cache.at(30.0)) == pytest.approx(_power(cache.at(-10.0)), rel=POWER_TOL_REL)


# --- windows, reroutes and energy -------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["ray", "thin"])
def test_power_is_conserved_through_la1131(la1131, glass, model):
    cache = _cache(la1131, glass, _laser(1.0), model)
    p0 = _power(cache.at(cache.s_range()[0]))
    for s in (-5.0, 0.0, 2.67, 5.34, 30.0, 51.8, cache.s_range()[1]):
        assert _power(cache.at(s)) == pytest.approx(p0, rel=POWER_TOL_REL), s


def test_grid_does_not_depend_on_apertures(la1131, glass):
    """AC-10: the clipped and the unclipped run share every grid, so their power ratio isolates the aperture."""
    bare = dataclasses.replace(la1131, surfaces=tuple(dataclasses.replace(s, apertures=()) for s in la1131.surfaces))
    grid = GridSpec(n=128, preview_n=64, n_max=512, auto_promote=False)  # a2's Nyquist ratio sees the clip
    clipped = _cache(la1131, glass, _laser(8.0), grid=grid, preview=True)
    free = _cache(bare, glass, _laser(8.0), grid=grid, preview=True)
    for s in (-10.0, -2.0, 2.67, 20.0):
        a, b = clipped.at(s), free.at(s)
        assert (a.u.shape, a.dx, a.dy) == (b.u.shape, b.dx, b.dy)
    assert _power(clipped.at(2.67)) < _power(free.at(2.67))


def test_window_grows_to_the_a2_ray_envelope_of_a_diverging_element(glass):
    """A biconcave lens spreads the beam past the source window; the input is zero-padded so a2 keeps it."""
    lens = {"glass_name": "N-BK7", "model_glass": None}
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=-1.0 / 15.0, thickness=4.0, semi_diameter=10.0, **lens),
            make_surface(2, curv=1.0 / 15.0, thickness=20.0, semi_diameter=10.0),
            make_surface(3),
        ],
        wavelengths_um=(WL_UM,),
    )
    cache = _cache(system, glass, _laser(1.5), preview=True)
    before, after = cache.at(-1.0), cache.at(4.0)
    assert after.u.shape[1] > before.u.shape[1]
    assert _power(after) == pytest.approx(_power(before), rel=POWER_TOL_REL)
    assert not any(code == "energy_loss" for code, _ in cache.warnings)


def test_nyquist_warning_reroutes_to_a_finer_grid(la1131, glass, monkeypatch):
    """An a2 result with nyquist_ratio > 1 is recomputed on a 2× finer input grid up to the tier cap."""
    real = inverse_aim.build_operator
    seen = []

    def aliasing(*args, **kw):
        op = real(*args, **kw)

        def call(field, pilot):
            if kw.get("out_s_mm") is None:  # the element calls (an in-glass entry plane has its out_s_mm)
                seen.append(field.u.shape[0])
            res = op(field, pilot)
            ratio = 3.0 if field.u.shape[0] < 256 else 0.5
            return dataclasses.replace(res, diagnostics={**res.diagnostics, "nyquist_ratio": ratio})

        return call

    monkeypatch.setattr(inverse_aim, "build_operator", aliasing)
    cache = _cache(la1131, glass, _laser(), grid=GridSpec(n=128, n_max=512))
    assert seen == [128, 256]
    element_input = cache._pieces[0].end[0]
    assert cache.at(5.34).u.shape[0] == 256 and cache.at(5.34).dx == pytest.approx(element_input.dx / 2.0)
    assert any(code == "grid_promoted" for code, _ in cache.warnings)
    promoted = [w for w in cache.warnings if w[0] == "grid_promoted"]
    assert isinstance(cache.warnings_at(5.34), list)
    assert set(promoted) <= set(cache.warnings_at(2.67)) and set(promoted) <= set(cache.warnings_at(30.0))
    assert not set(promoted) & set(cache.warnings_at(-5.0))  # before the element: not its warning
    seen.clear()
    _cache(la1131, glass, _laser(), grid=GridSpec(n=128, n_max=512, auto_promote=False))
    assert seen == [128]


def test_energy_loss_in_a_segment_reroutes_to_a_wider_window(la1131, glass, monkeypatch):
    """A free segment off by more than ENERGY_LOSS_WARN_REL is recomputed with the window doubled."""
    widths = []  # input widths of the calls over the last gap (S2 to the image, 44.2 mm)

    @dataclasses.dataclass(frozen=True)
    class Lossy(Pop4):
        def __call__(self, field, pilot, ds, medium):
            res = Pop4.__call__(self, field, pilot, ds, medium)
            if ds > 40.0:
                widths.append(field.u.shape[0])
                if len(widths) == 1:
                    return dataclasses.replace(res, diagnostics={**res.diagnostics, "energy_ratio": 0.9})
            return res

    module, attr = ENTRYPOINTS["propagator.pop4"].split(":")
    monkeypatch.setattr(sys.modules[module], attr, Lossy())
    cache = _cache(la1131, glass, _laser(), "thin", grid=GridSpec(n=128, n_max=1024))
    assert widths[1] == 2 * widths[0]
    assert cache._pieces[-1].start[0].u.shape[0] == widths[1]
    assert any("창 확대" in text for _, text in cache.warnings)
    assert any("창 확대" in text for _, text in cache.warnings_at(30.0))  # inside the rerouted segment
    assert any("창 확대" in text for _, text in cache.warnings_at(cache.s_range()[1]))
    assert not any("창 확대" in text for _, text in cache.warnings_at(3.0))  # upstream of it


# --- field cache -----------------------------------------------------------------------------------------


def test_waist_plane_is_cached_when_pop4_gives_no_waist_extra(glass, monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class NoWaist(Pop4):
        def __call__(self, field, pilot, ds, medium):
            res = Pop4.__call__(self, field, pilot, ds, medium)
            return PropResult(res.field, res.pilot, {}, res.diagnostics, res.warnings, res.pop_case)

    system = _paraxial(100.0, 200.0)
    reference = _cache(system, glass, _laser())
    module, attr = ENTRYPOINTS["propagator.pop4"].split(":")
    monkeypatch.setattr(sys.modules[module], attr, NoWaist())
    cache = _cache(system, glass, _laser())
    assert len(cache.waist_s_mm) == 1 and cache.waist_s_mm[0] == pytest.approx(reference.waist_s_mm[0])
    seg = cache._pieces[-1]
    assert seg.waist is not None
    w = seg.waist[0]
    assert w.s_mm == pytest.approx(seg.start[0].s_mm + seg.waist_d)
    assert second_moment_radius(cache.at(cache.waist_s_mm[0]))[0] == pytest.approx(
        second_moment_radius(reference.at(reference.waist_s_mm[0]))[0], rel=1e-3
    )


def test_ideal_section_is_the_pilot_gaussian_on_the_wave_grid(la1131_ray):
    for s in (-10.0, 2.67, 30.0, 51.8):
        field, pilot = la1131_ray.at(s), la1131_ray.pilot_at(s)
        ideal = la1131_ray.ideal_at(s)
        assert ideal.shape == field.u.shape
        assert float(ideal.sum()) * field.dx * field.dy == pytest.approx(la1131_ray._power, rel=1e-6)
        b = -np.linalg.inv(np.asarray(pilot.Q)).imag[0, 0]
        w_pilot = math.sqrt(pilot.wl0_mm / (math.pi * b))
        x = (np.arange(ideal.shape[1]) - ideal.shape[1] // 2) * field.dx
        row = ideal[ideal.shape[0] // 2]
        sigma = math.sqrt(float(np.sum(row * x * x) / np.sum(row)))
        assert 2.0 * sigma == pytest.approx(w_pilot, rel=1e-3)


def test_medium_mask_marks_the_glass_between_the_sag_surfaces(la1131, glass):
    cache = _cache(la1131, glass, _laser(5.0), preview=True)
    s = 2.67
    mask, field = cache.medium_mask(s), cache.at(s)
    x = (np.arange(mask.shape[1]) - mask.shape[1] // 2) * field.dx
    r = np.hypot(*np.meshgrid(x, x))
    radius = 1.0 / la1131.surfaces[1].curv
    r_edge = math.sqrt(radius**2 - (radius - s) ** 2)  # the plane meets the front sphere here (11.42 mm)
    assert mask[r < r_edge - 2.0 * field.dx].all()
    assert not mask[r > r_edge + 2.0 * field.dx].any()
    assert not cache.medium_mask(-5.0).any() and not cache.medium_mask(20.0).any()


def test_queries_are_memoised_and_outside_the_range_extrapolate(la1131_ray):
    assert la1131_ray.at(12.5) is la1131_ray.at(12.5)
    lo, hi = la1131_ray.s_range()
    beyond = la1131_ray.at(hi + 0.5)
    assert beyond.s_mm == hi + 0.5 and _power(beyond) == pytest.approx(la1131_ray._power, rel=POWER_TOL_REL)
    origin_end = np.asarray(la1131_ray.at(hi).frame.matrix)[:3, 3]
    np.testing.assert_allclose(np.asarray(beyond.frame.matrix)[:3, 3] - origin_end, [0.0, 0.0, 0.5], atol=FRAME_TOL)
    assert la1131_ray.at(lo - 1.0).s_mm == lo - 1.0
    with pytest.raises(ValueError):
        la1131_ray.at(math.nan)


def test_point_source_starts_as_an_exact_sphere_about_the_point(la1131, glass):
    source = PointSource(WL_UM, (0.0, 0.0), 40.0, 0.05)
    cache = _cache(la1131, glass, source, "thin", preview=True)
    assert cache.s_range()[0] == -40.0
    before = cache._pieces[1].start[0]  # first surface input plane
    assert before.representation == "sphere_exact" and before.ref_R == pytest.approx((40.0, 40.0))
    between = cache.at(-20.0)  # halfway to the point: the same sphere scaled concentrically
    assert between.ref_R == pytest.approx((20.0, 20.0)) and between.dx == pytest.approx(before.dx / 2.0)
    assert _power(between) == pytest.approx(_power(before), rel=1e-6)
    # a hard-edged cone outgrows pop4's beam-following Fresnel grid after the lens: the loss is reported
    lost = _power(cache.at(20.0)) / _power(before) < 1.0 - pl.ENERGY_LOSS_WARN_REL
    assert not lost or any(code == "energy_loss" for code, _ in cache.warnings_at(20.0))
    assert not any(code == "energy_loss" for code, _ in cache.warnings_at(-20.0))


def test_aberrated_focus_keeps_power_and_a_linear_far_field(la1131, glass):
    """W2 note (I2 R3): LA1131 filled to r ≈ 9 mm focuses with several waves of spherical aberration; the
    window sizing (a2 envelope, Nyquist and energy reroutes) keeps the power through the caustic and past it,
    and the diverging beam grows linearly with the distance from the focus."""
    system = dataclasses.replace(
        la1131,
        surfaces=(
            *la1131.surfaces[:-2],
            dataclasses.replace(la1131.surfaces[-2], thickness=125.0 - 5.34),
            la1131.surfaces[-1],
        ),
    )
    cache = _cache(system, glass, _laser(3.0), grid=GridSpec(n=256, n_max=1024))
    p0 = cache._power
    for s in (5.34, 30.0, 50.0, 51.8, 52.5, 60.0, 100.0, 125.0):
        assert _power(cache.at(s)) == pytest.approx(p0, rel=pl.ENERGY_LOSS_WARN_REL), s
    r100, r125 = (second_moment_radius(cache.at(s))[0] for s in (100.0, 125.0))
    assert r125 / r100 == pytest.approx((125.0 - 51.8) / (100.0 - 51.8), rel=0.02)
    assert not any(code == "energy_loss" for code, _ in cache.warnings)


# --- I4 R1 review fixes -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("w0_mm", "waist_s"), [(2.5e-3, -46.3), (5e-3, -100.0)], ids=["fiber_at_bfl", "w5um"])
def test_fast_diverging_laser_is_sampled_by_its_own_beam(la1131, glass, w0_mm, waist_s):
    """I4 R1 H1: a fiber-like waist far before the lens must not collapse to a one-pixel source; the section
    before the lens follows the analytic w(z) (q oracle), 0.10x and 0.19x of it before the fix."""
    cache = _cache(la1131, glass, _laser(w0_mm, waist_s), grid=GridSpec())
    zr = math.pi * w0_mm**2 / (WL_UM * 1e-3)
    for s in (waist_s, waist_s + 0.5 * (-1.0 - waist_s), -1.0):
        w = w0_mm * math.hypot(1.0, (s - waist_s) / zr)
        assert second_moment_radius(cache.at(s))[0] == pytest.approx(w, rel=FOCUS_TOL_REL), s
    assert not any(code in ("energy_loss", "nyquist") for code, _ in cache.warnings_at(-1.0))


def _with_iris(system, after_index, gap_mm, radius_mm):
    """``system`` with an air surface ``gap_mm`` after surface ``after_index`` carrying a circular aperture."""
    surfs = list(system.surfaces)
    k = after_index
    iris = make_surface(
        k + 1,
        thickness=surfs[k].thickness - gap_mm,
        apertures=(Aperture("circ", 0.0, radius_mm, radius_mm, 0.0, 0.0, False),),
    )
    head = [*surfs[:k], dataclasses.replace(surfs[k], thickness=gap_mm), iris]
    tail = [dataclasses.replace(s, index=s.index + 1) for s in surfs[k + 1 :]]
    return build_system([*head, *tail], wavelengths_um=system.wavelengths_um)


def test_air_aperture_that_clips_nothing_changes_nothing(glass):
    """I4 R1 H2: a non-clipping iris after a PARAXIAL lens leaves the Fresnel focus as it is (r1 was +472 %). Every
    surface model builds this system alike (PARAXIAL operator, a1 iris), so one model is run (I4 R1 LOW)."""
    model = "thin"
    a, z = 41.06, 187.5
    lens = _paraxial(z, z, aperture=a)
    source = PlaneWaveSource(0.532, 2.0 * a)
    plain = _cache(lens, glass, source, model, preview=True)
    with_iris = _cache(_with_iris(lens, 1, 10.0, 60.0), glass, source, model, preview=True)
    assert [p.lo for p in with_iris._pieces] == [p.lo for p in plain._pieces]  # no station at the iris
    np.testing.assert_array_equal(with_iris.at(z).u, plain.at(z).u)


def test_air_aperture_keeps_the_segment_binding(glass):
    """I4 R1 H2: a clipping iris (r = 35 mm, 5 mm behind the a = 41 mm lens) keeps the PARAXIAL Fresnel binding;
    the focus is the Fresnel Airy focus of the iris, r1 = 0.6098·λ·182.5/35 (one model: all build it alike)."""
    model = "thin"
    a, z = 41.06, 187.5
    lens = _paraxial(z, z, aperture=a)
    source = PlaneWaveSource(0.532, 2.0 * a)
    plain = _cache(lens, glass, source, model, preview=True)
    with_iris = _cache(_with_iris(lens, 1, 5.0, 35.0), glass, source, model, preview=True)
    assert with_iris._pieces[-1].lo == 5.0  # the iris is a station
    seg = with_iris._pieces[-1]
    assert (seg.prop.theta_max_rad, seg.prop.debye_rad) == (0.0, 0.0)
    focus = with_iris.at(z)
    r1 = 0.6098 * 0.532e-3 * (z - 5.0) / 35.0
    assert abs(_ring_and_peak(focus)[0] * focus.dx - r1) <= 1.5 * focus.dx  # (5.7x wider with the binding dropped)
    assert plain.at(z).u.shape  # the lens alone builds too


def _ring_and_peak(field):
    """(first dark-ring pixel, peak amplitude) on the central row."""
    row = np.abs(field.u[field.u.shape[0] // 2]).astype(float)
    c = row.size // 2
    return next(i for i in range(c + 1, row.size - 1) if row[i] < row[i - 1] and row[i] <= row[i + 1]) - c, row[c]


def test_air_aperture_clips_the_beam(glass):
    """D20 at an air-to-air iris 1 mm behind an f = 100 mm lens: an r = 1 mm iris passes 1 − exp(−2a²/w²)."""
    clipped = _cache(_with_iris(_paraxial(100.0, 200.0), 1, 1.0, 1.0), glass, _laser(1.0))
    open_ = _cache(_with_iris(_paraxial(100.0, 200.0), 1, 1.0, 30.0), glass, _laser(1.0))
    assert [op_piece.lo for op_piece in clipped._pieces] == [-10.0, 0.0, 1.0]  # the iris is its own station
    q = 1.0 / (1.0 / complex(0.0, math.pi / (WL_UM * 1e-3)) - 1.0 / 100.0) + 1.0  # q at the iris
    w = math.sqrt(-WL_UM * 1e-3 / (math.pi * (1.0 / q).imag))
    ratio = _power(clipped.at(1.0)) / _power(open_.at(1.0))
    assert ratio == pytest.approx(1.0 - math.exp(-2.0 / w**2), rel=0.01)


def test_warnings_at_lists_only_upstream_warnings(la1131, glass):
    """I4 R1 M1: the source-side section does not show the lens's Nyquist or the focus segment's warnings."""
    cache = _cache(la1131, glass, _laser(3.0), preview=True)
    downstream = {w for w in cache.warnings if w[0] in ("nyquist", "fresnel_invalid", "grid_promoted")}
    assert downstream, "the test case must produce lens/focus warnings"
    assert isinstance(cache.warnings_at(-5.0), list)
    assert not downstream & set(cache.warnings_at(-5.0))
    assert downstream <= set(cache.warnings_at(cache.s_range()[1]))


def test_envelope_window_does_not_depend_on_upstream_apertures(glass):
    """I4 R1 M2: the a2 envelope of element 2 is sized from the unclipped beam: a field already clipped by an
    upstream aperture gets the same window as the unclipped one."""
    lens = {"glass_name": "N-BK7", "model_glass": None}
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1.0 / 200.0, thickness=4.0, semi_diameter=12.0, **lens),
            make_surface(2, thickness=10.0, semi_diameter=12.0),
            make_surface(3, curv=-1.0 / 20.0, thickness=15.0, semi_diameter=12.0, **lens),
            make_surface(4, curv=1.0 / 20.0, thickness=30.0, semi_diameter=12.0),
            make_surface(5),
        ],
        wavelengths_um=(WL_UM,),
    )
    build = pl._Build(pl.WavePipeline(system, glass, _laser(2.5), GridSpec(n=128, n_max=1024)), None, False)
    cache = build.run()
    op = next(o for o in build.ops if o.first == 3)
    field, pilot = next(p for p in cache._pieces if isinstance(p, pl._Segment) and p.hi == build.labels[3]).end
    x = (np.arange(field.u.shape[1]) - field.u.shape[1] // 2) * field.dx
    clipped = dataclasses.replace(field, u=(field.u * (np.hypot(*np.meshgrid(x, x)) <= 2.0)).astype(np.complex64))
    open_window = build._fit_envelope(op, field, pilot).u.shape
    assert open_window[0] > field.u.shape[0]  # the diverging element needs a wider window
    assert build._fit_envelope(op, clipped, pilot).u.shape == open_window


def test_ray_cosines_are_the_wavefront_normals():
    x, y = np.array([3.0, 0.0]), np.array([0.0, 4.0])
    u = np.ones((4, 4), np.complex64)
    pilot = pilot_from_waist((1.0, 1.0), (-50.0, -50.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    exact = Field(u, 1.0, 1.0, WL_UM, 1.0, 0.0, "sphere_exact", None, (-20.0, 40.0), IDENTITY_FRAME)
    a, b = pl._ray_cosines(exact, pilot, x, y)
    np.testing.assert_allclose(a, [-3.0 / math.hypot(3.0, 20.0), 0.0])
    np.testing.assert_allclose(b, [0.0, 4.0 / math.hypot(4.0, 40.0)])
    plane = Field(u, 1.0, 1.0, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    a, b = pl._ray_cosines(plane, pilot, x, y)
    c = np.linalg.inv(np.asarray(pilot.Q)).real
    np.testing.assert_allclose(a, c[0, 0] * x)
    assert a[0] > 0.0  # diverging 50 mm after the waist


def test_seed_is_the_parabasal_block_of_each_traversed_surface(la1131, glass, monkeypatch):
    seeds = []
    real = inverse_aim.build_operator

    def spy(system, glass_, chief, first, wl, **kw):
        seeds.append((chief, first, kw["end_surface_index"], kw["jacobian_seed"]))
        return real(system, glass_, chief, first, wl, **kw)

    monkeypatch.setattr(inverse_aim, "build_operator", spy)
    build = pl._Build(pl.WavePipeline(la1131, glass, _laser(), GRID), None, True)
    cache = build.run()
    chief, first, end, seed = seeds[0]
    mats = parabasal_matrices(build.free, chief, WL_UM, glass)
    for i in range(first, end + 1):
        np.testing.assert_array_equal(seed(i), mats[i - chief.start_surface])
    field = cache._pieces[0].end[0]
    assert build._seed_ok(field, first)
    m = np.asarray(field.frame.matrix).copy()
    m[:3, 0], m[:3, 1] = m[:3, 1].copy(), -m[:3, 0]  # transverse axes turned by 90°
    rotated = dataclasses.replace(field, frame=Frame(tuple(tuple(float(v) for v in r) for r in m)))
    assert not build._seed_ok(rotated, first)


def test_point_source_has_nothing_behind_the_point(la1131, glass):
    """I4 R1 L4: s below a point source's plane is behind the emitter: ValueError, not a clamped delta."""
    cache = _cache(la1131, glass, PointSource(WL_UM, (0.0, 0.0), 40.0, 0.05), "thin", preview=True)
    with pytest.raises(ValueError, match="behind"):
        cache.at(-41.0)
    assert cache.at(-40.0).s_mm == -40.0


def test_capped_preview_focus_is_reported(glass):
    """I4 R1 L2: when the tier cap stops the Fresnel-focus padding the section says it is undersampled."""
    cache = _cache(_paraxial(100.0, 100.0, aperture=5.0), glass, PlaneWaveSource(WL_UM, 10.0), preview=True)
    assert any(code == "nyquist" and "초점" in text for code, text in cache.warnings_at(100.0))


# --- I4 V1 test-adequacy additions ------------------------------------------------------------------------


def _q_focus(q_at_lens: complex, powers_and_gaps, n_glass: float):
    """Reduced-q oracle (D10): ``powers_and_gaps`` is [(P, d, n_after)] applied in order (1/Q' = 1/Q − P,
    Q' = Q + d/n); returns (Q after the list, n) with Q = q/n."""
    big_q, n = q_at_lens, 1.0
    for p, d, n_after in powers_and_gaps:
        big_q = 1.0 / (1.0 / big_q - p)
        n = n_after
        big_q = big_q + d / n
    return big_q, n


def _waist_from_reduced(big_q: complex, n: float, s_mm: float) -> tuple[float, float, float]:
    """(s of the waist, w0, zR) of a reduced Q at plane s in index n."""
    q = big_q * n  # physical q = (s − s_waist) + i·zR
    zr = q.imag
    return s_mm - q.real, math.sqrt(WL_UM * 1e-3 * zr / (math.pi * n)), zr


def test_diverging_beam_into_a_paraxial_lens_focuses_at_the_q_oracle(glass):
    """V1-1: a laser 40 mm past its waist (inside zR = 49.6 mm, so a curved ``plane`` field) is re-referenced to
    ``sphere_quad`` before the f = 30 mm PARAXIAL lens; the focus must be the q oracle's (33.5 mm, w0 0.083 mm).
    A flipped re-referencing phase doubles the 1/R ≈ 1/101 mm⁻¹ incoming curvature and moves the focus."""
    w0, f_mm = 0.1, 30.0
    zr0 = math.pi * w0 * w0 / (WL_UM * 1e-3)
    big_q, n = _q_focus(complex(40.0, zr0), [(1.0 / f_mm, 0.0, 1.0)], 1.0)
    s_w, w0_out, zr = _waist_from_reduced(big_q, n, 0.0)
    cache = _cache(_paraxial(f_mm, s_w + 3.0 * zr), glass, _laser(w0, -40.0))  # PARAXIAL runs the same in every model
    assert second_moment_radius(cache.at(s_w))[0] == pytest.approx(w0_out, rel=FOCUS_TOL_REL)
    for d in (-zr, zr):
        assert second_moment_radius(cache.at(s_w + d))[0] == pytest.approx(math.sqrt(2.0) * w0_out, rel=FOCUS_TOL_REL)


def test_diverging_beam_through_a_thin_model_singlet_focuses_at_the_q_oracle(la1131, glass):
    """V1-1 for a1: the same diverging beam through LA1131 (thin model, a1 per surface) against a reduced-q trace
    of the sphere, the glass and the plano face; n from the glass provider at the beam's wavelength."""
    w0 = 0.1
    zr0 = math.pi * w0 * w0 / (WL_UM * 1e-3)
    n_glass = glass.indices(la1131, WL_UM)[1]
    r1, t = 1.0 / la1131.surfaces[1].curv, la1131.surfaces[1].thickness
    big_q, n = _q_focus(complex(40.0, zr0), [((n_glass - 1.0) / r1, t, n_glass), (0.0, 0.0, 1.0)], 1.0)
    s_w, w0_out, _ = _waist_from_reduced(big_q, n, t)
    system = dataclasses.replace(
        la1131,
        surfaces=(
            *la1131.surfaces[:2],
            dataclasses.replace(la1131.surfaces[2], thickness=s_w + 20.0 - t),
            la1131.surfaces[3],
        ),
    )
    cache = _cache(system, glass, _laser(w0, -40.0), "thin")
    radii = [second_moment_radius(cache.at(s_w + d))[0] for d in (-2.0, 0.0, 2.0)]
    assert radii[1] == pytest.approx(w0_out, rel=FOCUS_TOL_REL)
    assert radii[1] < min(radii[0], radii[2])


def _two_element_system(r_element, r_iris):
    """(with apertures, without): two N-BK7 elements, circular apertures r_element on every glass surface and an
    air iris r_iris between them."""
    lens = {"glass_name": "N-BK7", "model_glass": None}
    ap = (Aperture("circ", 0.0, r_element, r_element, 0.0, 0.0, False),)
    iris = (Aperture("circ", 0.0, r_iris, r_iris, 0.0, 0.0, False),)
    surfaces = [
        make_surface(0, thickness=math.inf),
        make_surface(1, curv=1.0 / 100.0, thickness=4.0, semi_diameter=12.0, apertures=ap, **lens),
        make_surface(2, thickness=10.0, semi_diameter=12.0, apertures=ap),
        make_surface(3, thickness=10.0, apertures=iris),
        make_surface(4, curv=1.0 / 60.0, thickness=4.0, semi_diameter=12.0, apertures=ap, **lens),
        make_surface(5, thickness=60.0, semi_diameter=12.0, apertures=ap),
        make_surface(6),
    ]
    bare = [dataclasses.replace(s, apertures=()) for s in surfaces]
    return build_system(surfaces, wavelengths_um=(WL_UM,)), build_system(bare, wavelengths_um=(WL_UM,))


_GRID_PLANES = (-10.0, 0.0, 2.0, 4.0, 9.0, 14.0, 16.0, 18.0, 25.0, 50.0, 78.0)


def _grids_equal(a, b, label):
    for s in _GRID_PLANES:
        fa, fb = a.at(s), b.at(s)
        assert fa.u.shape == fb.u.shape, (label, s)
        window_a = (fa.u.shape[1] * fa.dx, fa.u.shape[0] * fa.dy)
        window_b = (fb.u.shape[1] * fb.dx, fb.u.shape[0] * fb.dy)
        np.testing.assert_allclose([fa.dx, fa.dy, *window_a], [fb.dx, fb.dy, *window_b], rtol=1e-12)


@pytest.mark.parametrize(("r_element", "r_iris"), [(5.0, 4.0), (8.0, 6.0)], ids=["hard_clip", "light_clip"])
def test_grid_of_a_multi_element_system_does_not_depend_on_apertures(glass, r_element, r_iris):
    """V1-2 / R1 M2 (AC-10): a two-element system with apertures on both elements and a clipping iris shares
    every grid (N, pitch, window) with the same system without apertures, in both tiers, with the field-driven
    reroutes off. The sizing rules (source, a2 envelope, routing fit, Fresnel focus) never read apertures."""
    clipped, bare = _two_element_system(r_element, r_iris)
    grid = dataclasses.replace(GRID, auto_promote=False)
    for preview in (True, False):
        a = _cache(clipped, glass, _laser(3.0), grid=grid, preview=preview)
        b = _cache(bare, glass, _laser(3.0), grid=grid, preview=preview)
        _grids_equal(a, b, preview)
        assert _power(a.at(78.0)) < _power(b.at(78.0))  # the apertures do clip


@pytest.mark.parametrize(("r_element", "r_iris"), [(5.0, 4.0), (8.0, 6.0)], ids=["hard_clip", "light_clip"])
def test_clipped_grid_changes_only_through_a_reported_reroute(glass, r_element, r_iris):
    """With reroutes on, the iris's edge-diffraction ripple (kept by the one-sided concentric leg iris → element 2,
    W5 P3) reaches element 2's input; a2's Nyquist ratio sees it and the clipped run refines its grid (264 vs 132,
    full tier). That is a field-driven reroute, not aperture-driven sizing (lead decision, W4 e9f602d): the grids
    agree up to element 2 and the difference comes with a grid_promoted warning for element 2."""
    clipped, bare = _two_element_system(r_element, r_iris)
    a = _cache(clipped, glass, _laser(3.0), grid=GRID)
    b = _cache(bare, glass, _laser(3.0), grid=GRID)
    for s in _GRID_PLANES[:7]:  # source to the element 2 input (s = 24)
        assert (a.at(s).u.shape, a.at(s).dx) == (b.at(s).u.shape, pytest.approx(b.at(s).dx, rel=1e-12)), s
    assert a.at(78.0).u.shape != b.at(78.0).u.shape  # the clipped run refines element 2 ...
    assert any(code == "grid_promoted" and "면 4..5" in text for code, text in a.warnings_at(78.0))  # ... reported
    assert not any(code == "grid_promoted" and "면 4..5" in text for code, text in b.warnings_at(78.0))


def test_decentred_element_labels_its_off_vertex_hits_by_the_local_z(la1131, glass):
    """V1-3: LA1131 decentred by 2 mm (COORDBRK) is hit 2 mm off its vertex: the S1 label is the vertex s plus
    the sag there (not the vertex s alone), the field sits on the traced hit, and the exit label is the
    plano face's vertex s."""
    cb = make_surface(1, "COORDBRK", parm=((1, 0.0), (2, 2.0), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0)))
    rest = [dataclasses.replace(s, index=s.index + 1) for s in la1131.surfaces[1:]]
    system = build_system([la1131.surfaces[0], cb, *rest], wavelengths_um=la1131.wavelengths_um)
    build = pl._Build(pl.WavePipeline(system, glass, _laser(0.5), GRID), None, True)
    cache = build.run()
    radius = 1.0 / la1131.surfaces[1].curv
    sag = radius - math.sqrt(radius**2 - 2.0**2)
    vs = vertex_s_mm(system)
    assert build.labels[2] == pytest.approx(vs[2] + sag, abs=1e-9)
    assert build.labels[2] - vs[2] > 0.07  # a vertex-only label would be off by the 77 µm sag
    after = cache.at(build.labels[2])
    np.testing.assert_allclose(np.asarray(after.frame.matrix)[:3, 3], build.chief.pos[2, 0], atol=FRAME_TOL)
    assert after.n > 1.5
    np.testing.assert_allclose(
        np.asarray(cache.at(build.labels[3]).frame.matrix)[:3, 3], build.chief.pos[3, 0], atol=FRAME_TOL
    )
    assert build.labels[3] == pytest.approx(vs[3], abs=1e-9)  # plano face: local z of the hit is 0 (D19)
    assert cache.at(build.labels[3]).s_mm == build.labels[3]


# --- I4 R1 re-review ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("w0_mm", "waist_s"), [(2.5e-3, -46.3), (5e-3, -100.0), (0.02, -100.0)], ids=["fiber_at_bfl", "w5um", "w20um"]
)
def test_analytic_source_leg_keeps_the_source_power(la1131, glass, w0_mm, waist_s):
    """I4 R1 re-review N1: the analytic laser leg keeps P = P(s0) on every plane up to and after the lens (it grew
    as w(s)², x2.1e6 for the fiber), and ideal_at carries the same power as at() on the same plane."""
    cache = _cache(la1131, glass, _laser(w0_mm, waist_s), grid=GridSpec(), preview=True)
    p0 = _power(cache.at(cache.s_range()[0]))
    for s in (waist_s + 5.0, 0.5 * (waist_s - 1.0), -1.0, -1e-6):
        assert _power(cache.at(s)) == pytest.approx(p0, rel=1e-6), s
        field = cache.at(s)
        assert float(cache.ideal_at(s).sum()) * field.dx * field.dy == pytest.approx(p0, rel=1e-6), s
    assert _power(cache.at(2.67)) == pytest.approx(p0, rel=pl.ENERGY_LOSS_WARN_REL)


def test_power_is_conserved_with_the_waist_away_from_the_source_plane(la1131, glass):
    """AC-10 style with a converging laser (waist 30 mm behind SURF 1, w0 50 µm, zR 12 mm): P at a plane in every segment
    equals the source power within ENERGY_LOSS_WARN_REL (only far-out apertures at 12.7 mm)."""
    cache = _cache(la1131, glass, _laser(0.05, 30.0), grid=GRID)
    p0 = _power(cache.at(cache.s_range()[0]))
    for s in (-5.0, -1e-6, 2.67, 5.34, 20.0, 40.0, cache.s_range()[1]):
        assert _power(cache.at(s)) == pytest.approx(p0, rel=pl.ENERGY_LOSS_WARN_REL), s


def test_surface_warnings_apply_from_their_surface_on(la1131, glass):
    """I4 R1 re-review N2: a chief ray blocked at SURF 2 warns energy_loss from SURF 2's plane on, not on the
    source plane or inside the glass before it."""
    from optray.contracts.zmx_types import Aperture

    obsc = (Aperture("circ", 0.0, 0.5, 0.5, 0.0, 0.0, True),)  # central obscuration on the plano face
    surfaces = list(la1131.surfaces)
    surfaces[2] = dataclasses.replace(surfaces[2], apertures=(*surfaces[2].apertures, *obsc))
    system = dataclasses.replace(la1131, surfaces=tuple(surfaces))
    cache = _cache(system, glass, _laser(2.0), "thin", preview=True)
    blocked = [w for w in cache.warnings if w[0] == "energy_loss" and "chief" in w[1]]
    assert blocked, cache.warnings
    assert not set(blocked) & set(cache.warnings_at(-5.0))
    assert not set(blocked) & set(cache.warnings_at(2.67))
    assert set(blocked) <= set(cache.warnings_at(5.34)) and set(blocked) <= set(cache.warnings_at(30.0))


# --- W5 P1: input_field (contract v1.9 C1) -----------------------------------------------------------------


def _plane_coords(plane):
    ny, nx = plane.shape
    return (np.arange(nx) - nx // 2)[None, :] * plane.dx_mm, (np.arange(ny) - ny // 2)[:, None] * plane.dy_mm


def _rotated_frame(frame):
    """``frame`` with its transverse axes turned by 90° about local z (another basis for the same plane)."""
    m = np.asarray(frame.matrix).copy()
    m[:3, 0], m[:3, 1] = m[:3, 1].copy(), -m[:3, 0]
    return Frame(tuple(tuple(float(v) for v in r) for r in m))


def _disc_input(plane, a, wl_um=WL_UM):
    """The plane-wave source field rebuilt from the public plane query (anti-aliased disc, waist pilot)."""
    u = pl._disc(a, plane.shape, plane.dx_mm, plane.dy_mm)
    field = Field(u, plane.dx_mm, plane.dy_mm, wl_um, plane.n, plane.s_mm, "plane", None, None, plane.frame)
    pilot = pilot_from_waist((a, a), (plane.s_mm, plane.s_mm), plane.s_mm, plane.n, wl_um, plane.frame)
    return field, pilot


@pytest.mark.parametrize("preview", [True, False])
def test_input_plane_is_the_source_plane_of_the_build(la1131, glass, preview):
    source = PlaneWaveSource(WL_UM, 8.0)
    pipe = pl.WavePipeline(la1131, glass, source, GRID)
    assert isinstance(pipe, InputFieldPipeline)
    plane = pipe.input_plane(preview=preview)
    assert isinstance(plane, InputPlane)
    cache = pipe.build_cache(preview=preview)
    s0 = cache.s_range()[0]
    assert plane.s_mm == s0
    assert plane.shape == ((GRID.preview_n,) * 2 if preview else (GRID.n,) * 2)
    assert plane.n == 1.0 and plane.dx_mm == pytest.approx(2.0 * pl.DISC_WINDOW_MARGIN * 4.0 / plane.shape[1])
    np.testing.assert_allclose(np.asarray(plane.frame.matrix), np.asarray(cache.at(s0).frame.matrix), atol=FRAME_TOL)


@pytest.mark.parametrize("model", ["ray", "thin"])
def test_input_field_equal_to_the_source_field_reproduces_the_cache(la1131, glass, model):
    """C1: the plane-wave source field passed back as input_field (rebuilt from the plane query) gives the
    same cache, bit for bit, at every plane (source side, in the glass, after the lens, at the image)."""
    source = PlaneWaveSource(WL_UM, 8.0)
    plain = _cache(la1131, glass, source, model)
    plane = pl.WavePipeline(la1131, glass, source, GRID, model).input_plane()
    given = _cache(la1131, glass, source, model, input_field=_disc_input(plane, 4.0))
    assert given.s_range() == plain.s_range()
    for s in (plane.s_mm, -3.0, 0.0, 2.67, 5.34, 30.0, plain.s_range()[1]):
        a, b = plain.at(s), given.at(s)
        np.testing.assert_array_equal(b.u, a.u)
        assert (b.dx, b.dy, b.representation, b.frame) == (a.dx, a.dy, a.representation, a.frame), s
        np.testing.assert_array_equal(given.ideal_at(s), plain.ideal_at(s))
    assert given.warnings == plain.warnings


def test_point_source_input_field_enters_on_the_first_operator_plane(la1131, glass):
    """C1 for a PointSource: the plane is the first operator's input tangent plane (the exact sphere about the
    point); the same sphere passed back reproduces every section from that plane on, bit for bit, and planes
    before it have no field (the input says nothing about them)."""
    source = PointSource(WL_UM, (0.0, 0.0), 40.0, 0.05)
    plain = _cache(la1131, glass, source, "thin", preview=True)
    plane = pl.WavePipeline(la1131, glass, source, GRID, "thin").input_plane(preview=True)
    assert plane.s_mm == 0.0
    a = 40.0 * math.tan(math.asin(0.05))
    u = pl._disc(a, plane.shape, plane.dx_mm, plane.dy_mm)
    field = Field(u, plane.dx_mm, plane.dy_mm, WL_UM, 1.0, 0.0, "sphere_exact", None, (40.0, 40.0), plane.frame)
    q = 1.0 / (1.0 / 40.0 - 1j * WL_UM * 1e-3 / (math.pi * a * a))
    pilot = pl.PilotState(np.eye(2) * q, 0.0, 1.0, WL_UM, plane.frame)
    given = _cache(la1131, glass, source, "thin", preview=True, input_field=(field, pilot))
    assert given.s_range() == (0.0, plain.s_range()[1])
    for s in (0.0, 2.67, 5.34, 30.0):
        np.testing.assert_array_equal(given.at(s).u, plain.at(s).u)
    with pytest.raises(ValueError, match="behind"):
        given.at(-1.0)


def test_laser_input_field_matches_the_analytic_source_leg(la1131, glass):
    """C1 for a laser: the TEM00 field passed back is walked to the lens by pop4 instead of the analytic leg;
    the sections agree with the source-built cache within the numerics (power, radius)."""
    source = _laser(1.0)
    plain = _cache(la1131, glass, source)
    plane = pl.WavePipeline(la1131, glass, source, GRID).input_plane()
    x, y = _plane_coords(plane)
    pilot = pilot_from_waist((1.0, 1.0), (0.0, 0.0), plane.s_mm, 1.0, WL_UM, plane.frame)
    q_inv = 1.0 / complex(pilot.Q[0, 0])
    u = np.exp(-0.5j * pilot.k0_per_mm * (x * x + y * y) * q_inv).astype(np.complex64)
    field = Field(u, plane.dx_mm, plane.dy_mm, WL_UM, 1.0, plane.s_mm, "plane", None, None, plane.frame)
    given = _cache(la1131, glass, source, input_field=(field, pilot))
    for s in (-5.0, 2.67, 30.0, 46.3):
        assert _power(given.at(s)) == pytest.approx(_power(plain.at(s)), rel=POWER_TOL_REL), s
        assert second_moment_radius(given.at(s))[0] == pytest.approx(
            second_moment_radius(plain.at(s))[0], rel=FOCUS_TOL_REL
        ), s


def test_hg01_input_focuses_through_a_paraxial_lens_as_the_analytic_mode(glass):
    """C1: an HG01 mode (waist w = 1 mm on the source plane) through an f = 100 mm PARAXIAL lens is the HG01 of
    the same q at the focus: x radius w', y radius √3·w' (D4σ of HG_n is w√(2n+1)), node on y = 0, and the
    intensity profile equals |HG01(q')|² (the Gouy phase drops out of a single mode)."""
    f_mm, w = 100.0, 1.0
    system = _paraxial(f_mm, 2.0 * f_mm)
    source = _laser(w, -10.0)
    plane = pl.WavePipeline(system, glass, source, GRID).input_plane()
    assert plane.s_mm == -10.0
    x, y = _plane_coords(plane)
    pilot = pilot_from_waist((w, w), (-10.0, -10.0), -10.0, 1.0, WL_UM, plane.frame)
    u = (y / w * np.exp(-(x * x + y * y) / (w * w))).astype(np.complex64)
    field = Field(u, plane.dx_mm, plane.dy_mm, WL_UM, 1.0, -10.0, "plane", None, None, plane.frame)
    cache = _cache(system, glass, source, input_field=(field, pilot))
    big_q, n = _q_focus(complex(10.0, math.pi * w * w / (WL_UM * 1e-3)), [(1.0 / f_mm, 0.0, 1.0)], 1.0)
    s_w, w0, _ = _waist_from_reduced(big_q, n, 0.0)
    focus = cache.at(s_w)
    rx, ry = second_moment_radius(focus)
    assert rx == pytest.approx(w0, rel=FOCUS_TOL_REL)
    assert ry == pytest.approx(math.sqrt(3.0) * w0, rel=FOCUS_TOL_REL)
    ny, nx = focus.u.shape
    xx, yy = np.meshgrid((np.arange(nx) - nx // 2) * focus.dx, (np.arange(ny) - ny // 2) * focus.dy)
    oracle = yy * yy * np.exp(-2.0 * (xx * xx + yy * yy) / (w0 * w0))
    got = np.abs(focus.u.astype(np.complex128)) ** 2
    oracle *= got.sum() / oracle.sum()
    assert np.abs(got - oracle).sum() / got.sum() < FOCUS_TOL_REL
    assert got[ny // 2].max() < 1e-3 * got.max()  # the node stays on y = 0
    assert _power(focus) == pytest.approx(_power(field), rel=POWER_TOL_REL)


@pytest.mark.parametrize("defect", ["shape", "pitch", "s", "frame", "wavelength", "pilot", "pilot_frame", "tier"])
def test_input_field_off_the_plane_is_rejected(la1131, glass, defect):
    source = PlaneWaveSource(WL_UM, 8.0)
    plane = pl.WavePipeline(la1131, glass, source, GRID).input_plane()
    field, pilot = _disc_input(plane, 4.0)
    given = {
        "shape": (dataclasses.replace(field, u=np.zeros((64, 64), np.complex64)), pilot),
        "pitch": (dataclasses.replace(field, dx=2.0 * field.dx), pilot),
        "s": (dataclasses.replace(field, s_mm=field.s_mm + 1.0), dataclasses.replace(pilot, s_mm=pilot.s_mm + 1.0)),
        "frame": (dataclasses.replace(field, frame=field.frame.translated_along_z(1.0)), pilot),
        "wavelength": (dataclasses.replace(field, wl0_um=0.5), dataclasses.replace(pilot, wl0_um=0.5)),
        "pilot": (field, dataclasses.replace(pilot, s_mm=pilot.s_mm + 1.0)),
        "pilot_frame": (field, dataclasses.replace(pilot, frame=_rotated_frame(pilot.frame))),  # R3b LOW 9
        "tier": (field, pilot),  # built for the full tier, used for the preview
    }[defect]
    with pytest.raises(ValueError, match="input_field"):
        _cache(la1131, glass, source, preview=defect == "tier", input_field=given)


def _tem00_input(plane, w, waist_s, wl_um=WL_UM):
    """TEM00 of waist ``w`` at ``waist_s`` on the input plane (``plane`` representation) and its pilot."""
    x, y = _plane_coords(plane)
    pilot = pilot_from_waist((w, w), (waist_s, waist_s), plane.s_mm, plane.n, wl_um, plane.frame)
    q_inv = 1.0 / complex(pilot.Q[0, 0])
    u = np.exp(-0.5j * pilot.k0_per_mm * (x * x + y * y) * q_inv).astype(np.complex64)
    return Field(u, plane.dx_mm, plane.dy_mm, wl_um, plane.n, plane.s_mm, "plane", None, None, plane.frame), pilot


def _tilted(field, sin_x):
    """``field`` tilted by direction cosine ``sin_x`` along the frame x axis (phase −k0·x·sinθ, D18)."""
    x, _ = _plane_coords(pl._plane_of(field))
    u = (field.u * np.exp(-1j * field.k0_per_mm * field.n * sin_x * x)).astype(np.complex64)
    return dataclasses.replace(field, u=u)


def _centroid(field):
    inten = np.abs(field.u.astype(np.complex128)) ** 2
    x, y = _plane_coords(pl._plane_of(field))
    total = inten.sum()
    return float((inten * x).sum() / total), float((inten * y).sum() / total)


def _replay_cases(glass, la1131):
    """(cache, own input, planes): source-built plane wave and point source, a C1 laser into a PARAXIAL lens."""
    plane_wave = PlaneWaveSource(WL_UM, 8.0)
    cases = []
    for model in ("ray", "thin"):
        cache = _cache(la1131, glass, plane_wave, model)
        cases.append((cache, _disc_input(cache.plane, 4.0)[0], (-30.0, -3.0, 0.0, 2.67, 5.34, 30.0, 46.0, 60.0)))
    point = PointSource(WL_UM, (0.0, 0.0), 40.0, 0.05)
    cache = _cache(la1131, glass, point, "thin", preview=True)
    own = cache._pieces[1].start[0]  # the exact sphere on the first operator's input plane
    cases.append((cache, own, (0.0, 2.67, 5.34, 30.0)))
    system, source = _paraxial(100.0, 150.0), _laser(1.0, -10.0)
    plane = pl.WavePipeline(system, glass, source, GRID).input_plane()
    given = _tem00_input(plane, 1.0, -10.0)
    cache = _cache(system, glass, source, input_field=given)
    cases.append((cache, given[0], (-20.0, -10.0, 0.0, 50.0, 99.0, 99.9, 100.0, 150.0, 160.0)))
    return cases


def test_replay_of_the_build_input_equals_at(la1131, glass):
    """C2: the build's own input replayed through the frozen chain is at(s), bit for bit, on every kind of plane:
    before the source plane (extrapolated), the source plane, a gap, the glass (element interior), just after an
    element, the pilot-waist anchor of a focus segment, the range end and past it."""
    assert isinstance(_cache(la1131, glass, PlaneWaveSource(WL_UM, 8.0), "thin", preview=True), ReplayableFieldCache)
    for cache, own, planes in _replay_cases(glass, la1131):
        for s in planes:
            a, b = cache.at(s), cache.replay(own, s)
            np.testing.assert_array_equal(b.u, a.u, err_msg=f"s = {s}")
            assert (b.s_mm, b.dx, b.dy, b.representation, b.frame) == (a.s_mm, a.dx, a.dy, a.representation, a.frame)
            assert not any("replay" in text for _, text in cache.replay_warnings()), (s, cache.replay_warnings())
    paraxial = _replay_cases(glass, la1131)[-1][0]
    assert any(isinstance(p, pl._Segment) and p.waist is not None for p in paraxial._pieces)  # 99.x use the waist


def _paraxial_laser(glass, f_mm=100.0, w=1.0):
    """C1 build of a TEM00 (waist w on the source plane s = −10) into an f PARAXIAL lens, and its input."""
    system, source = _paraxial(f_mm, 1.5 * f_mm), _laser(w, -10.0)
    given = _tem00_input(pl.WavePipeline(system, glass, source, GRID).input_plane(), w, -10.0)
    return _cache(system, glass, source, input_field=given), given[0]


def test_tilted_beam_replay_shifts_the_paraxial_focus_by_f_theta(glass):
    """C2: the TEM00 tilted by sinθ, replayed on the on-axis build of an f = 100 mm PARAXIAL lens, lands on the same
    grid at x = f·sinθ in the focal plane (the chief of a tilted beam from the source plane: 10·θ at the lens, then
    θ − 10θ/f), and at x = 40·sinθ on the lens side (s = 30, before the lens); y unchanged, power kept, no warning.
    The shift is half the focal spot w0′ = λf/(πw), inside the frozen focus window (±3 w0′)."""
    f_mm, w = 100.0, 1.0
    cache, own = _paraxial_laser(glass, f_mm, w)
    w0 = WL_UM * 1e-3 * f_mm / (math.pi * w)
    sin_x = 0.5 * w0 / f_mm
    for s, shift in ((f_mm, f_mm * sin_x), (-5.0, 5.0 * sin_x), (50.0, (10.0 + 50.0 * (1.0 - 10.0 / f_mm)) * sin_x)):
        out, on_axis = cache.replay(_tilted(own, sin_x), s), cache.at(s)
        assert (out.u.shape, out.dx, out.dy, out.frame) == (on_axis.u.shape, on_axis.dx, on_axis.dy, on_axis.frame)
        cx, cy = _centroid(out)
        assert cx - _centroid(on_axis)[0] == pytest.approx(shift, rel=FOCUS_TOL_REL), s
        assert abs(cy) < 1e-3 * shift
        assert _power(out) == pytest.approx(_power(own), rel=POWER_TOL_REL)
        assert not any(code == "nyquist" for code, _ in cache.replay_warnings()), (s, cache.replay_warnings())


def test_tilt_past_the_frozen_grid_warns_nyquist(glass):
    """C2: an input tilt stepping the phase by 0.6π per pixel is past the π/2 rule on the input grid itself: replay
    warns nyquist; an untilted replay is clean again. (The fresnel2 focus-window walk-off that this test also pinned
    was the fresnel2 waist-grid defect, fixed by lane fresnel2-grid.)"""
    laser, tem00 = _paraxial_laser(glass)
    laser.replay(_tilted(tem00, 0.3 * WL_UM * 1e-3 / tem00.dx), -5.0)
    assert any(code == "nyquist" and "기울기" in text for code, text in laser.replay_warnings())
    laser.replay(tem00, 100.0)
    assert not any(code == "nyquist" for code, _ in laser.replay_warnings())


def test_tilted_plane_wave_replay_keeps_its_power_through_the_fresnel2_focus(glass):
    """fresnel2-grid (W5 P3b): the plane-wave focus window is now the step-1 DFT period, not the on-axis Airy spot
    (±14 µm): a 4e-4 tilt that moves the spot 40 µm keeps its power and lands at f·θ, with no power warning (its
    tilted band is wider than the build's fresnel2 waist window, so the leg takes its own grid with a nyquist note,
    R3c F1)."""
    cache = _cache(_paraxial(100.0, 150.0), glass, PlaneWaveSource(WL_UM, 10.0))
    own = _disc_input(cache.plane, 5.0)[0]
    focus = cache.replay(_tilted(own, 4e-4), 100.0)
    assert _power(focus) == pytest.approx(_power(cache.at(100.0)), rel=pl.ENERGY_LOSS_WARN_REL)
    power = [w for w in cache.replay_warnings() if w[0] == "energy_loss" or (w[0] == "nyquist" and "전력" in w[1])]
    assert not power, cache.replay_warnings()  # the band may take its own fresnel2 grid (a note), power is kept
    assert _centroid(focus)[0] - _centroid(cache.at(100.0))[0] == pytest.approx(100.0 * 4e-4, rel=FOCUS_TOL_REL)


def test_replay_rejects_what_it_cannot_reproduce(la1131, glass):
    """C2: an analytic TEM00 source leg has no pop4 call to replay (build with input_field instead); a field off
    the input plane is rejected; a point source has no field before its input plane."""
    with pytest.raises(ValueError, match="input_field"):
        laser = _cache(la1131, glass, _laser(1.0), preview=True)
        laser.replay(laser.at(laser.s_range()[0]), 10.0)
    cache = _cache(la1131, glass, PlaneWaveSource(WL_UM, 8.0), "thin", preview=True)
    own = _disc_input(cache.plane, 4.0)[0]
    with pytest.raises(ValueError, match="input plane"):
        cache.replay(dataclasses.replace(own, dx=2.0 * own.dx), 10.0)
    point = _cache(la1131, glass, PointSource(WL_UM, (0.0, 0.0), 40.0, 0.05), "thin", preview=True)
    with pytest.raises(ValueError, match="before the input plane"):
        point.replay(point._pieces[1].start[0], -20.0)


def test_led_sources_are_rejected_with_an_input_field(la1131, glass):
    plane = pl.WavePipeline(la1131, glass, PlaneWaveSource(WL_UM, 8.0), GRID).input_plane()
    led = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 50.0)
    with pytest.raises(ValueError, match="LED"):
        pl.WavePipeline(la1131, glass, led, GRID, input_field=_disc_input(plane, 4.0))


# --- W5 P3: routing pilot from the element's ray moments ------------------------------------------------------

LA1131_BFL_MM = 46.3  # Thorlabs back focal length from the plano face (AGENTS.md, spec PDF)
_ABERRATED = [(2.5e-3, -46.3), (5.0, 0.0)]


@pytest.mark.parametrize(("w0_mm", "waist_s"), _ABERRATED, ids=["fiber_2p5um_at_bfl", "laser_w5"])
def test_aberrated_la1131_keeps_power_from_the_lens_to_20_mm_past_the_bfl(la1131, glass, w0_mm, waist_s):
    """W5 P3 acceptance (full tier): a 2.5 µm fiber at s = −46.3 (kept 37 % after the lens: a2 aliased at the 2048
    cap, then fresnel2 through the paraxial pilot's 34 µm virtual waist at s = −625) and a w = 5 mm laser (lost 1.3 %
    past the focus) keep the power within ENERGY_LOSS_WARN_REL on every plane from the lens exit to 20 mm past the
    BFL, with no energy_loss warning and the a2 output on its fitted sphere within Nyquist."""
    cache = _cache(la1131, glass, _laser(w0_mm, waist_s), grid=GridSpec())
    assert cache._pieces[-1].ideal is not None  # the routing pilot walks the image-side segment
    exit_s = la1131.surfaces[1].thickness
    bfl = exit_s + LA1131_BFL_MM
    for s in (exit_s, 5.5, 10.0, 20.0, 30.0, 40.0, 44.0, bfl - 2.0, bfl, bfl + 2.0, bfl + 5.0, bfl + 10.0, bfl + 20.0):
        assert _power(cache.at(s)) == pytest.approx(cache._power, rel=pl.ENERGY_LOSS_WARN_REL), s
        assert not any(code == "energy_loss" for code, _ in cache.warnings_at(s)), (s, cache.warnings_at(s))
    assert not any(code == "nyquist" and "면 1..2" in text for code, text in cache.warnings)


def test_routing_keeps_ideal_at_paraxial(la1131, glass, monkeypatch):
    """ideal_at and pilot_at under the routing pilot are the paraxial ones (AC-11): the same Q as a build with the
    routing off, while the field walks with the embedded pilot."""
    routed = _cache(la1131, glass, _laser(5.0), grid=GridSpec(), preview=True)
    monkeypatch.setattr(pl, "M2_ROUTE_MIN", math.inf)
    paraxial = _cache(la1131, glass, _laser(5.0), grid=GridSpec(), preview=True)
    assert paraxial._pieces[-1].ideal is None and routed._pieces[-1].ideal is not None
    for s in (10.0, 30.0, 51.0, 60.0):
        np.testing.assert_allclose(np.asarray(routed.pilot_at(s).Q), np.asarray(paraxial.pilot_at(s).Q), rtol=1e-12)
        assert routed.pilot_at(s).s_mm == s
    route = routed._pieces[-1].start[1]
    assert route.s_waist_mm[0] < paraxial.pilot_at(30.0).s_waist_mm[0]  # the fitted focus lies before the paraxial one


def test_well_corrected_elements_keep_the_paraxial_pilot(la1131, glass):
    """An element whose embedded M² stays below M2_ROUTE_MIN (LA1131 at w = 1 mm, AC-11's beam) is routed by the
    paraxial pilot exactly as before."""
    cache = _cache(la1131, glass, _laser(1.0))
    assert all(p.ideal is None for p in cache._pieces if isinstance(p, pl._Segment))


def test_replay_of_a_routed_build_equals_at(la1131, glass):
    """C2 with the routing pilot: the frozen chain carries the one refinement and the fitted reference."""
    source, grid = _laser(5.0), GridSpec(n=256, preview_n=128, n_max=1024)
    plane = pl.WavePipeline(la1131, glass, source, grid).input_plane(preview=True)
    given = _tem00_input(plane, 5.0, 0.0)
    cache = _cache(la1131, glass, source, grid=grid, preview=True, input_field=given)
    step = next(s for s in cache.chain if isinstance(s, pl._OpStep))
    assert step.post is not None and step.refine is not None
    seg = cache.chain[-1]  # D5: the image-side segment runs a caustic Debye leg (bound in the plan for replay)
    assert [leg[0] for leg in seg.frozen(seg.start, seg.length).plan][:1] == ["debye_caustic"]
    for s in (2.67, 5.34, 30.0, 51.0):
        np.testing.assert_array_equal(cache.replay(given[0], s).u, cache.at(s).u)


def _measured_step_notes(warnings):
    return [text for code, text in warnings if code == "nyquist" and "잔여 위상 계단" in text]


def test_routed_residual_is_measured_on_lit_pixels(la1131, glass):
    """I5 R3b LOW 8: the routed element's fitted-sphere Nyquist ratio is predicted by the build's rays, which do not see
    an input phase the pilot does not carry. A symmetric phase grating on the input (no mean tilt, so no input-tilt
    note) steps the element output's residual (LA1131 w = 3 mm): the largest wrapped step over lit pixels
    (|u| ≥ 0.1·max) above 3π/4 warns nyquist, in the replay to the element output and in the build of that input.
    Both sides of the limit: grating amplitude 4 (2.67 rad/px) warns; amplitude 2 (1.76 rad/px, above the π/2
    design margin but below 3π/4) and the plain input (0.84 rad/px) stay silent."""
    source, grid = _laser(3.0), GridSpec(n=256, preview_n=128, n_max=1024)
    plane = pl.WavePipeline(la1131, glass, source, grid).input_plane()
    given = _tem00_input(plane, 3.0, 0.0)
    cache = _cache(la1131, glass, source, grid=grid, input_field=given)
    step = next(p for p in cache.chain if isinstance(p, pl._OpStep))
    assert step.post is not None  # routed
    assert not any(code == "nyquist" for code, _ in cache.warnings_at(step.end_label))
    x, _ = _plane_coords(plane)
    for m, warns in ((0.0, False), (2.0, False), (4.0, True)):
        grating = dataclasses.replace(
            given[0], u=(given[0].u * np.exp(1j * m * np.cos(2.0 * math.pi * x))).astype(np.complex64)
        )
        cache.replay(grating, step.end_label)
        assert bool(_measured_step_notes(cache.replay_warnings())) == warns, (m, cache.replay_warnings())
    built = _cache(la1131, glass, source, grid=grid, input_field=(grating, given[1]))
    assert _measured_step_notes(built.warnings_at(step.end_label))


def test_measured_residual_step_is_silent_on_hard_edged_ac_builds(la1131, glass):
    """I5 R3b LOW 8: the routed element outputs of AC-16 (the corner point hx −10, hy +10: 1.63 rad/px over
    |u|² ≥ 1e-2·peak) and AC-10's clipped hybrid build (built to the π/2 margin, 1.57 rad/px) carry no measured-step
    note. Their steps above π/2 sit on the hard edge's dim rim (|u|² 1e-3..1.2e-2 of peak, 3e-5..3e-3 of the power),
    which the 0.1·max lit rule leaves out."""
    from tests.ac.test_ac10_energy import CLIPPED_W_MM
    from tests.ac.test_ac10_energy import _build_cache as _ac10_cache
    from tests.ac.test_ac16_distortion import C as AC16
    from tests.ac.test_ac16_distortion import _load_system, _point_source

    system = _load_system()
    ac16 = pl.WavePipeline(system, glass, _point_source(system, -10.0, 10.0), GridSpec(n=AC16["n"], pad=2), "ray")
    cache = ac16.build_cache()
    assert not _measured_step_notes(cache.warnings_at(cache.s_range()[1]))
    ac10 = _ac10_cache(la1131, CLIPPED_W_MM, "hybrid")
    assert not _measured_step_notes(ac10.warnings_at(ac10.s_range()[1]))


def _defocus_oracle(wl_um, a, r_conv, d, dx, n):
    """Exact ASM of a uniform disc of radius ``a`` converging to ``r_conv`` (exp(+i·k·r²/(2·r_conv)), D18) over
    ``d``: the intensity on an n×n grid of pitch dx (pad 2)."""
    k = 2.0 * math.pi / (wl_um * 1e-3)
    x = (np.arange(n) - n // 2) * dx
    xx, yy = np.meshgrid(x, x)
    r2 = xx * xx + yy * yy
    u = np.zeros((2 * n, 2 * n), complex)
    u[n // 2 : n // 2 + n, n // 2 : n // 2 + n] = (r2 <= a * a) * np.exp(1j * k * r2 / (2.0 * r_conv))
    f = np.fft.fftfreq(2 * n, dx)
    fx, fy = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(k * k - (2.0 * math.pi) ** 2 * (fx * fx + fy * fy), 0.0))
    out = np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(u)) * np.exp(-1j * (kz - k) * d))
    return np.abs(np.fft.fftshift(out)[n // 2 : n // 2 + n, n // 2 : n // 2 + n]) ** 2, x


def _radial(intensity, dx, dy, bins):
    ny, nx = intensity.shape
    xx, yy = np.meshgrid((np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy)
    idx = np.digitize(np.hypot(xx, yy).ravel(), bins)
    prof = np.bincount(idx, weights=intensity.ravel(), minlength=bins.size + 1)[1 : bins.size]
    cnt = np.bincount(idx, minlength=bins.size + 1)[1 : bins.size]
    prof = prof / np.maximum(cnt, 1)
    return prof / (prof * bins[1:] * np.diff(bins)).sum()  # radial density normalised to unit power


@pytest.mark.parametrize("s", [50.0, 100.0])
def test_stopped_converging_cone_keeps_the_geometric_disc(glass, s):
    """lead / led-section red case: a point 60 mm before a PARAXIAL f = 50 lens with a 2 mm stop converges to
    s = 300; sections before that focus are the stopped disc (r = 2·(300 − s)/300) with its edge ringing. They
    were a centre-peaked blob (fresnel2 through the focus plane, whose pilot-following window cuts the Airy
    rings; 11 % power lost). Profile within 3 % L2 of an exact ASM, power within 1 %, no energy_loss."""
    wl = 0.53
    system = _paraxial(50.0, 350.0, aperture=2.0)
    cache = _cache(system, glass, PointSource(wl, (0.0, 0.0), 60.0, 0.05), grid=GridSpec(n=512))
    field = cache.at(s)
    p_lens = _power(cache.at(0.0))
    assert _power(field) == pytest.approx(p_lens, rel=pl.ENERGY_LOSS_WARN_REL)
    assert not any(code == "energy_loss" for code, _ in cache.warnings_at(s))
    oracle, _ = _defocus_oracle(wl, 2.0, 300.0, s, 0.005, 1024)
    bins = np.linspace(0.0, 2.0 * (300.0 - s) / 300.0 * 1.3, 80)
    got = _radial(np.abs(field.u.astype(complex)) ** 2, field.dx, field.dy, bins)
    ref = _radial(oracle, 0.005, 0.005, bins)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 0.03


def test_segment_binds_the_build_hand_off_plan(la1131, glass):
    """W5 P3b D3: every pop4 segment carries the hand-off plan of its build call (Pop4.handoff), so at() queries
    and replays from its anchors take the build's cut and padding, not one planned from their own field."""
    cache = _cache(la1131, glass, _laser(5.0), grid=GridSpec(n=256, n_max=1024))
    segs = [p for p in cache._pieces if isinstance(p, pl._Segment) and not p.analytic and p.length > 0.0]
    assert segs and all(p.prop.handoff is not None for p in segs)
    seg = segs[-1]
    unbound = dataclasses.replace(seg.prop, handoff=None)
    assert seg.prop.handoff == unbound.handoff_plan(*seg.start, seg.length)


def test_replay_through_a_padded_hand_off_lands_on_the_build_grid(la1131, glass):
    """I5 V3b LOW: behaviourally, a replay through a segment whose hand-off plan pads the input (LA1131, w = 3 mm
    laser: the BFL leg pads 128² → 158²; since R3b LOW 5's plane-field bound the landscape.zmx point source of the
    first version no longer pads) lands on at(s)'s grid: the untilted replay equals at(s), and an input whose own plan
    would differ (a disc of half the radius: another band, another padding) still lands on the build's grid, because
    the replay takes the bound plan."""
    source = _laser(3.0)
    plane = pl.WavePipeline(la1131, glass, source, GRID).input_plane()
    x, y = _plane_coords(plane)
    pilot = pilot_from_waist((3.0, 3.0), (0.0, 0.0), plane.s_mm, 1.0, WL_UM, plane.frame)
    u = np.exp(-0.5j * pilot.k0_per_mm * (x * x + y * y) / complex(pilot.Q[0, 0])).astype(np.complex64)
    field = Field(u, plane.dx_mm, plane.dy_mm, WL_UM, 1.0, plane.s_mm, "plane", None, None, plane.frame)
    cache = _cache(la1131, glass, source, input_field=(field, pilot))
    segs = [p for p in cache.chain if isinstance(p, pl._Segment) and not p.analytic and p.length > 0.0]
    plans = [dataclasses.replace(p.prop, handoff=None).handoff_plan(*p.start, p.length) for p in segs]
    seg = next(p for p, plan in zip(segs, plans, strict=True) if plan and plan[1])  # the build's own plan pads
    own = cache.chain[0].start[0]
    half = 0.5 * pl._support_half_widths(own)[0]
    small = dataclasses.replace(own, u=(own.u * (np.hypot(x, y) <= half)).astype(np.complex64))
    for s in (0.5 * (seg.lo + seg.hi), cache.s_range()[1]):
        a, b = cache.at(s), cache.replay(own, s)
        assert (b.u.shape, b.dx, b.dy) == (a.u.shape, a.dx, a.dy), s
        np.testing.assert_allclose(b.u, a.u, rtol=0.0, atol=1e-6 * float(np.abs(a.u).max()))
        other = cache.replay(small, s)
        assert (other.u.shape, other.dx, other.dy) == (a.u.shape, a.dx, a.dy), s


def test_a_window_crop_is_one_loss_per_segment():
    """I5 R3d N10 (with the oracle red test): a bound ASM window crop inside a replayed segment (pop4's PowerLoss) is
    part of the loss the segment reports against the build, so the segment gives one power note; a second segment
    that loses again still gives its own (R3c F4: one physical loss, one power warning, not one per replay)."""
    from optray.wave.propagators.pop4 import PowerLoss

    def plane(power):
        return types.SimpleNamespace(u=np.full((1, 1), math.sqrt(power)), dx=1.0, dy=1.0)

    crop = PowerLoss("nyquist", "[asm 0→1 mm] replay: 고정 ASM 창 밖 전력 0.03", 0.97)
    notes: list = []
    for _ in range(2):  # two segments, each cropping 3 % where the build kept everything
        res = types.SimpleNamespace(field=plane(0.97), warnings=(crop, ("grid_promoted", "격자 조정")))
        pl._pop_notes(res, plane(1.0), plane(1.0), plane(1.0), notes)
    power = [n for n in notes if n[0] in ("nyquist", "energy_loss")]
    assert len(power) == 2 and crop not in notes, notes
    assert [n for n in notes if n[0] == "grid_promoted"] == [("grid_promoted", "격자 조정")] * 2


def test_fresnel2_own_grid_replay_needs_no_own_build(monkeypatch):
    """R3d N1: a replay input whose band is wider than the build's fresnel2 waist window runs on its own fresnel2 grid
    (R3c F1). That is a grid adaptation, finer than the build's, not a sampling failure: the fallback and the pitch
    notes it causes downstream (a later bound ASM window, the target plane) are grid_promoted, so the imager (any
    replay nyquist of a kind the build lacks means "broke the frozen grids") keeps the replay. AC-14's paraxial 2f-2f
    sent 9 of 24 Abbe points to own builds; now none, and the image stays within 0.5 % rel L2 of the all-own-build
    image."""
    from optray.imaging import imager
    from tests.ac.test_ac14_2f2f import C as AC14
    from tests.ac.test_ac14_2f2f import _f_mask, _led_over_mask, _paraxial_2f2f

    system, mask = _paraxial_2f2f(), _f_mask(AC14["mask_size_mm"])
    grid = GridSpec(n=256, auto_promote=False, dx_mm=mask.dx_mm, dy_mm=mask.dy_mm)

    def run():
        last = None
        for acc in imager.image_mask(
            system, default_glass_provider(), _led_over_mask(-AC14["mask_s_mm"]), mask, AC14["image_s_mm"], grid, None
        ):
            last = acc
        return last

    acc = run()
    assert acc.n_own_builds == 0
    image = np.asarray(acc.image(), np.float64)
    monkeypatch.setattr(pl.PipelineCache, "replay_warnings", lambda self: [("nyquist", "R3d N1 test: own build")])
    ref = run()
    assert ref.n_own_builds > 0
    ref_image = np.asarray(ref.image(), np.float64)
    assert np.linalg.norm(image - ref_image) / np.linalg.norm(ref_image) < 0.005


# --- R3d N14 (rca-asm53 F1): the caustic grid at the cap --------------------------------------------------------------

AC08_TOL_REL = tomllib.loads((DATA.parent / "ac_constants.toml").read_text(encoding="utf-8"))["ac08"]["tol_rel"]


@pytest.fixture(scope="module")
def la1131_w5(la1131, glass):
    """LA1131 at w = 5 mm (the plan's P3 acceptance beam; its caustic grid wants N ≈ 1522) in both tiers of GridSpec():
    the session's preview (preview N 256, cap n = 512) and the full tier (cap n_max 2048)."""
    pipe = pl.WavePipeline(la1131, glass, LaserSource(WL_UM, (5.0, 5.0), 0.0, (1.0, 1.0)), GridSpec(), "ray")
    return pipe.build_cache(preview=True), pipe.build_cache()


def test_caustic_past_an_la1131_focus_in_both_tiers(la1131, glass, la1131_w5):
    """I5 R3d N14 (rca-asm53 F1). Red evidence: the capped caustic grid kept its λ/(3·NA) pitch, so the preview's 512 px
    focal window could not hold the caustic; the Debye DFT folded the outside light in and the next ASM leg cropped it
    (preview P 0.801, radius −24 % against the ray fan at 56.64 mm). At the cap the pitch now drops the oversample to 1
    before N is capped. Same field, both tiers, 56.64 mm:
    - full tier (n_max 2048): P ≥ 0.99, radius within [ac08].tol_rel of the fan;
    - preview (cap 512, lead decision: no full-tier cap for the preview): P ≥ 0.98 and radius within 6 % (measured
      0.9865, −5.1 %; the later legs at N 512 limit it), and it must say so: the concentric leg's nyquist and the
      cumulative energy_loss. A silent preview with that error fails."""
    from tests.unit.wave.test_pipeline_replay_oracle import _ray_fan_radii

    s = 56.64
    ((fx, fy),) = _ray_fan_radii(la1131, glass, 5.0, 2, [s])
    preview, full = la1131_w5
    field = full.at(s)
    assert _power(field) / full._power >= 0.99
    rx, ry = second_moment_radius(field)
    assert rx == pytest.approx(fx, rel=AC08_TOL_REL) and ry == pytest.approx(fy, rel=AC08_TOL_REL), (rx, fx)
    field = preview.at(s)
    assert _power(field) / preview._power >= 0.98
    rx, ry = second_moment_radius(field)
    assert rx == pytest.approx(fx, rel=0.06) and ry == pytest.approx(fy, rel=0.06), (rx, fx)
    warned = preview.warnings_at(s)
    assert any(code == "nyquist" and text.startswith("[concentric") for code, text in warned), warned
    assert any(code == "energy_loss" for code, _ in warned), warned


def test_caustic_grid_keeps_its_oversample_when_that_window_does_not_fold(la1131, glass):
    """I5 V3d F1: N14 dropped the caustic oversample to 1 whenever the grid was capped. At the full-tier cap that was
    a bad trade for a bare (aperture-free) LA1131 at w 16: its 1.5 window folds nothing (fold estimate 0), but the
    coarser pitch put the radius at +39..+49 % against the fan (49.54 / 51.64 / 55 / 56.64 mm: +39.0 / +49.2 / +42.2 /
    +40.8 %). The oversample now drops only when the 1.5 window would fold more than ENERGY_LOSS_WARN_REL; here it
    stays, back to the R3d radii (+8.6 / +2.3 / +4.3 / +4.5 %, with its large power loss warned)."""
    from tests.unit.wave.test_pipeline_replay_oracle import _ray_fan_radii

    bare = build_system([dataclasses.replace(s, apertures=()) for s in la1131.surfaces], wavelengths_um=(WL_UM,))
    cache = pl.WavePipeline(
        bare, glass, LaserSource(WL_UM, (16.0, 16.0), 0.0, (1.0, 1.0)), GridSpec(), "ray"
    ).build_cache()
    planes = (49.54, 51.64, 55.0, 56.64)
    for s, (fx, _) in zip(planes, _ray_fan_radii(bare, glass, 16.0, 2, planes), strict=True):
        err = second_moment_radius(cache.at(s))[0] / fx - 1.0
        assert 0.0 <= err <= 0.10, (s, err)
    assert any(code == "energy_loss" for code, _ in cache.warnings_at(56.64))


def _caustic_pupil_notes(warnings):
    return [text for code, text in warnings if code == "nyquist" and text.startswith("[debye_caustic")]


def test_caustic_debye_pupil_is_judged_on_lit_pixels_at_its_pad(la1131, glass, la1131_w5):
    """I5 R3d N2: DebyeFocus judged every caustic pupil against π/2 over |P| > 1e-4·max, where the pad-1 pupil's
    sign-flipping rim read 2.00 on every leg and every plane after it (LA1131 w 5, full tier). The leg now uses the
    shared lit-pixel step (|P| ≥ 0.1·max) against 3π/4 (a wrapped step reads at most π, the pad-1 alias limit). Both
    sides: the full tier (pupil steps ≈ 1.3–1.5 rad) is silent; at n_max 512 the lens-exit field and so the pupil
    are under-sampled (3.14 rad/px) and the leg warns."""
    full = la1131_w5[1]
    for s in (51.81, 56.64):  # the BFL and past it
        assert not _caustic_pupil_notes(full.warnings_at(s)), full.warnings_at(s)
    capped = _cache(la1131, glass, _laser(5.0))  # GRID: n_max 512
    assert any("동공 위상 계단" in text for text in _caustic_pupil_notes(capped.warnings_at(56.64)))


def test_concentric_residual_is_judged_on_lit_pixels_past_an_la1131_focus(la1131_w5):
    """I5 R3d N15: past the LA1131 w 5 caustic (full tier) the concentric leg from 51.04 mm warned "동심 전달 잔여 위상
    Nyquist 위반 3.00 rad" on every later plane: its watch read the residual over |u|² > 1e-4·peak, where a sign-flipping
    rim reads π. Over lit pixels (|u| ≥ 0.1·max) that residual steps 1.10 rad/px, its output 0.94: within the shared
    3π/4 limit, so the default P3 beam is silent there (test_concentric pins an aliasing residual that still warns)."""
    full = la1131_w5[1]
    for s in (51.81, 56.64):
        notes = [t for c, t in full.warnings_at(s) if c == "nyquist" and t.startswith("[concentric")]
        assert not notes, notes


def test_capped_caustic_grid_keeps_the_caustic_or_warns_at_the_caustic_leg(la1131_w5):
    """I5 R3d N14 (rca-asm53 red test 2): pop4 at n_max 512 on the preview's lens-exit field either matches the
    uncapped run (n_max 2048: P and radius) past the focus, or the caustic leg itself says that light falls outside its
    focal window (a power warning prefixed [debye_caustic): no silent fold that only the next ASM leg reveals."""
    seg = [p for p in la1131_w5[0].chain if isinstance(p, pl._Segment)][-1]
    (f0, p0), s = seg.start, 51.64
    capped, full = (
        dataclasses.replace(seg.prop, grid=GridSpec(n=128, preview_n=64, n_max=n), handoff=None)(
            f0, p0, s - f0.s_mm, seg.medium
        )
        for n in (512, 2048)
    )
    p_capped, p_full = (_power(r.field) / _power(f0) for r in (capped, full))
    matches = p_capped >= p_full - pl.ENERGY_LOSS_WARN_REL and second_moment_radius(capped.field)[0] == pytest.approx(
        second_moment_radius(full.field)[0], rel=AC08_TOL_REL
    )
    folded = [t for c, t in capped.warnings if c == "energy_loss" and t.startswith("[debye_caustic")]
    assert matches or folded, (p_capped, p_full, capped.warnings)


# --- rca-mask C1/C2: hard asymmetric mask through a PARAXIAL 4f (i5-r2 H2) -----------------------------------


def _f_mask_4f(m, n=256, dx=0.01, rho=2.0, wl=0.5):
    """AC-15-type 4f (f1 = 100, f2 = −m·f1, a STOP r = ρ on the Fourier plane) and the asymmetric hard 'F' mask
    (a disc plus a bar, off-centre) of rca-mask / i5-r2 H2."""
    f1 = 100.0
    f2 = -m * f1
    stop = make_surface(
        2, thickness=f2, apertures=(Aperture("circ", 0.0, rho, rho, 0.0, 0.0, False),), semi_diameter=rho, is_stop=True
    )
    system = build_system(
        [
            make_surface(0, thickness=f1),
            paraxial_surface(1, f1, f1),
            stop,
            paraxial_surface(3, f2, f2),
            make_surface(4),
        ],
        wavelengths_um=(wl,),
    )
    ax = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(ax, ax)
    t = (((x - 0.3) ** 2 + (y + 0.15) ** 2) < 0.12**2) | ((abs(x + 0.2) < 0.05) & (abs(y - 0.25) < 0.2))
    return system, t.astype(float), f1, f2


def _image_mask_caches(monkeypatch, system, glass, t, dx, out_s, n, odx, periodic=False):
    """Run the real imager (PlaneWaveSource, one Abbe point) and keep the pipeline caches it builds."""
    from optray.contracts.source_imaging_types import Mask
    from optray.imaging import imager

    caches = []
    real = imager._pipeline_factory()

    class Recording:
        def __init__(self, *args, **kw):
            self.pipe = real(*args, **kw)

        def __getattr__(self, name):
            return getattr(self.pipe, name)

        def build_cache(self, *args, **kw):
            cache = self.pipe.build_cache(*args, **kw)
            caches.append(cache)
            return cache

    monkeypatch.setattr(imager, "_pipeline_factory", lambda: Recording)
    grid = GridSpec(n=n, preview_n=n, n_max=n, auto_promote=False, dx_mm=odx, dy_mm=odx, pad=2)
    src = PlaneWaveSource(0.5, 4 * n * dx)
    image_mask = pl._resolve("image_mask")
    accs = list(image_mask(system, glass, src, Mask(t, dx, dx, periodic=periodic), out_s, grid, None))
    return accs[-1], caches


def _in_stop_power(cache, f1, rho=2.0):
    """Exact Fourier-plane power of the build's own input inside the stop r = ρ: its DFT spectrum at x = λ·f1·ν."""
    field = cache.chain[0].start[0]  # the build's input on the mask plane (illumination · t, the imager's grid)
    full = np.asarray(field.u, np.complex128) * np.exp(
        1j * pl._ref_phase(field, *pl._coords(field.u.shape, field.dx, field.dy))
    )
    n_big = 4 * max(full.shape)
    spec = np.abs(np.fft.fft2(full, (n_big, n_big))) ** 2
    fx, fy = np.fft.fftfreq(n_big, field.dx), np.fft.fftfreq(n_big, field.dy)
    inside = np.hypot(*np.meshgrid(fx, fy)) * field.wl0_mm * f1 <= rho
    return float(spec[inside].sum() / spec.sum())


def test_fourier_stop_clips_a_hard_masks_diffraction(glass, monkeypatch):
    """rca-mask C1: the r = 2 mm Fourier stop of a 4f clips the F mask's diffraction band (exact in-stop power 0.986),
    so it is an aperture station. The envelope rays along a flat illumination's normals (0.56 mm at the stop) judged it
    non-clipping and the station was dropped; the band rays at ±α_B reach 2.5 mm."""
    system, t, f1, _ = _f_mask_4f(-2)
    _, caches = _image_mask_caches(monkeypatch, system, glass, t, 0.01, f1 + 2 * 200.0, 256, 0.02)
    cache = next(c for c in caches if not c.is_preview)
    assert _in_stop_power(cache, f1) < 0.99  # the stop does clip this mask's diffraction
    assert any(abs(p.lo - f1) < 1e-9 for p in cache._pieces)  # the stop (s = f1) is a station


def test_fourier_stop_power_is_the_exact_in_stop_power(glass, monkeypatch):
    """rca-mask C1 + C2: after the 4f stop the power is the exact in-stop power of the build's input (0.986); the
    mask → lens-1 Fresnel1 leg at pad 2 kept half its alias period (2.5 mm) and cut the band (0.9614)."""
    system, t, f1, _ = _f_mask_4f(-2)
    _, caches = _image_mask_caches(monkeypatch, system, glass, t, 0.01, f1 + 2 * 200.0, 256, 0.02)
    cache = next(c for c in caches if not c.is_preview)
    assert _power(cache.at(f1)) / cache._power == pytest.approx(_in_stop_power(cache, f1), abs=2e-3)
    assert not any(code == "energy_loss" for code, _ in cache.warnings_at(f1))


@pytest.mark.parametrize(("m", "tol"), [(-2, 0.025), (-1, 0.01)], ids=["m-2", "m-1"])
def test_hard_mask_image_matches_exact_4f(glass, monkeypatch, m, tol):
    """i5-r2 H2 / rca-mask: the real pipeline's image of the asymmetric hard F mask through the PARAXIAL 4f agrees
    with fourier4f (exact periodic 4f). Measured with C1 + C2 (pipeline) and C3 (imager's band-limited field
    resample): rel. L2 0.0163 at m = −2 and 0.0020 at m = −1 (were 0.20 and 0.25); the bounds keep ~50 % and
    5× margin for numerics (tier grids, FFT round-off), well below the 0.2 a regression gives."""
    system, t, f1, f2 = _f_mask_4f(m)
    out_s, odx = f1 + 2.0 * f2, -m * 0.01
    pipe_acc, _ = _image_mask_caches(monkeypatch, system, glass, t, 0.01, out_s, 256, odx, periodic=False)
    exact_acc, _ = _image_mask_caches(monkeypatch, system, glass, t, 0.01, out_s, 256, odx, periodic=True)
    a, b = exact_acc.image(), pipe_acc.image()
    assert np.linalg.norm(b - a) / np.linalg.norm(a) <= tol
    assert not any(code == "energy_loss" for code, _ in getattr(pipe_acc, "warnings", []))


def test_replay_runs_the_builds_leg_plan(glass, monkeypatch):
    """rca-mask C2 / R3b M1: a replay runs the legs and Fresnel pads the build call made from its own anchor field
    (Pop4.plan, recorded per anchor and ds): a smooth Gaussian replayed on the F-mask build (whose broadband
    mask → lens leg runs at pad 1) lands on at(s)'s grid, although its own band would pick pad 2."""
    system, t, f1, f2 = _f_mask_4f(-2)
    _, caches = _image_mask_caches(monkeypatch, system, glass, t, 0.01, f1 + 2 * f2, 256, 0.02)
    cache = next(c for c in caches if not c.is_preview)
    first = cache.chain[0]
    assert any(leg[3] == 1 for leg in first.frozen(first.start, first.length).plan)  # the build's leg runs at pad 1
    own = first.start[0]
    x, y = _plane_coords(pl._plane_of(own))
    smooth = dataclasses.replace(own, u=np.exp(-(x * x + y * y) / 0.3**2).astype(np.complex64))
    for s in (0.5 * f1, f1, f1 + 2 * f2):
        a, b = cache.at(s), cache.replay(smooth, s)
        assert (b.u.shape, b.dx, b.dy) == (a.u.shape, a.dx, a.dy), s


def test_replay_of_a_wider_input_lands_on_the_build_grid(glass):
    """I5 R3b M1: a replay whose input is wider than the build's (TEM00 w = 0.44 mm on a w = 0.2 mm C1 build, waist
    200 mm before an f = 100 PARAXIAL lens) runs the build's legs and ASM windows (Pop4.plan): it lands on at(s)'s
    grid at every plane, where it re-decided them (source ASM window 128 → 130, the focus Fresnel leg as ASM) and
    came back 9× coarser at the focus with only a pitch note."""
    system, source = _paraxial(100.0, 150.0), _laser(0.2, -200.0)
    plane = pl.WavePipeline(system, glass, source, GRID).input_plane()
    cache = _cache(system, glass, source, input_field=_tem00_input(plane, 0.2, -200.0))
    wide = _tem00_input(plane, 0.44, -200.0)[0]
    for s in (-100.0, 0.0, 50.0, 100.0, 150.0):
        a, b = cache.at(s), cache.replay(wide, s)
        assert (b.u.shape, b.dx, b.dy) == (a.u.shape, a.dx, a.dy), s
        warned = cache.replay_warnings()
        assert not any("다름" in text for _, text in warned), (s, warned)  # no pitch mismatch
        adapted = {text for code, text in warned if code == "grid_promoted"}
        assert adapted <= {text for code, text in cache.warnings_at(s) if code == "grid_promoted"}, (s, adapted)


def test_band_rays_count_a_miss_as_clipping_and_sample_the_corners(glass, monkeypatch):
    """I5 R3c F7: (a) a band ray that misses an aperture surface (non-finite on it) counts as clipping, not as a pass;
    (b) the band rays also start on the support's bounding-box corners and leave with the full corner offsets
    (±α_x, ±α_y), not only the inscribed ellipse and the band disc (the square-mask corner case)."""
    system, t, f1, _ = _f_mask_4f(-2)
    _, caches = _image_mask_caches(monkeypatch, system, glass, t, 0.01, f1 + 400.0, 256, 0.02)
    cache = next(c for c in caches if not c.is_preview)
    field, pilot = cache.chain[0].start
    pipe = pl.WavePipeline(system, glass, PlaneWaveSource(0.5, 10.24), GridSpec(n=256), input_field=(field, pilot))
    build = pl._Build(pipe, None, False)
    build._prepare()
    build._source_band(field, pilot, 1)
    res, start = build.env_band
    p0, d0 = res.pos[0], res.dir[0]
    hx, hy = pl._support_half_widths(field)
    assert np.any(np.isclose(np.abs(p0[:, 0]), hx) & np.isclose(np.abs(p0[:, 1]), hy))  # bounding-box corners
    ax = np.max(np.abs(d0[:, 0]))
    corner = np.isclose(np.abs(d0[:, 0]), ax) & np.isclose(np.abs(d0[:, 1]), np.max(np.abs(d0[:, 1])))
    assert corner.any()  # full (±α_x, ±α_y) offsets
    missed = res.pos.copy()
    missed[2, 0] = np.nan  # one band ray misses surface 2 (the stop)
    build.env_band = (dataclasses.replace(res, pos=missed), start)
    assert build._band_clips(2)


def test_replay_warnings_belong_to_the_calling_thread(glass):
    """I5 R3b LOW 10: two threads replaying on one cache each read the warnings of their own last replay (a tilted
    input that warns, an untilted one that does not), not whichever replay finished last."""
    import threading

    laser, tem00 = _paraxial_laser(glass)
    tilted = _tilted(tem00, 0.3 * WL_UM * 1e-3 / tem00.dx)  # warns the input-tilt nyquist
    barrier = threading.Barrier(2)
    seen = {}

    def run(name, field):
        laser.replay(field, -5.0)
        barrier.wait()  # both replays done before either reads
        seen[name] = laser.replay_warnings()

    threads = [threading.Thread(target=run, args=a) for a in (("tilted", tilted), ("plain", tem00))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert any("기울기" in text for _, text in seen["tilted"])
    assert not any("기울기" in text for _, text in seen["plain"])


def test_ray_cosines_of_a_sphere_are_its_exact_normals_off_the_axes():
    """I5 R3b LOW 11: the sphere_exact normals at a diagonal point are x/√(x² + y² + R²) (the exact normal,
    pilot_m2.sphere_cosines), not the per-axis x/√(x² + R²) (1.4 mrad off at NA 0.2 on the diagonal); they feed the
    routing fan and the envelope rays."""
    x, y = np.array([7.0]), np.array([7.0])
    u = np.ones((4, 4), np.complex64)
    pilot = pilot_from_waist((1.0, 1.0), (-50.0, -50.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    exact = Field(u, 1.0, 1.0, WL_UM, 1.0, 0.0, "sphere_exact", None, (-45.0, -45.0), IDENTITY_FRAME)
    a, b = pl._ray_cosines(exact, pilot, x, y)
    r = math.sqrt(7.0**2 + 7.0**2 + 45.0**2)
    np.testing.assert_allclose([a[0], b[0]], [-7.0 / r, -7.0 / r], rtol=1e-12)
