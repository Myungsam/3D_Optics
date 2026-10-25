"""Real engine session (W4 engine-session): generations, cache rebuild, sections, side view, AC-22 model.

The wave pipeline is replaced by an in-test fake (``_FakePipeline`` / ``_FakeCache``) that implements the
``WavePipeline`` / ``FieldCache`` Protocols and is injected through ``Session(pipeline_factory=...)``.
Everything else (ZMX loading, glass, side view, paraxial data) is the real merged code.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import math
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import (
    ENTRYPOINTS,
    ENVELOPE_MIN_SAMPLES,
    S_CLAMPED_WARNING,
    CacheStatus,
    ProgressUpdate,
    SessionProtocol,
)
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import (
    ABBE_POINTS_DEFAULT,
    LED_PATCHES_DEFAULT,
    LaserSource,
    LedSource,
    Mask,
    PlaneWaveSource,
    PointSource,
    Spectrum,
)
from optray.contracts.wave_types import Field, FieldCache, GridSpec, WavePipeline
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.engine import scheduler as scheduler_mod
from optray.engine import session as session_mod
from optray.engine.session import Session
from optray.geometry.frames import vertex_s_mm
from optray.glass.catalog import default_glass_provider
from optray.paraxial.cardinal import cardinal_points

ZMX = Path(__file__).resolve().parents[2] / "data" / "zmx"
LA1131 = ZMX / "LA1131.zmx"
WL = 0.6328
WAIT_S = 10.0


# --- fake pipeline ---------------------------------------------------------------------------------


class _FakeCache:
    """Gaussian of radius ``w(s) = w0·(1 + |s|/100)`` on an n×n grid of pitch 8·w/n (FieldCache)."""

    def __init__(
        self, source, grid: GridSpec, preview: bool, s_range: tuple[float, float], factory: _FakeFactory, cancel=None
    ) -> None:
        self.is_preview = preview
        self._n = grid.preview_n if preview else grid.n
        self._w0 = source.w0_mm[0] if isinstance(source, LaserSource) else 1.0
        self._wl = getattr(source, "wl_um", WL)
        self._range = s_range
        self.calls = factory.calls
        self._factory = factory
        self._cancel = cancel  # the build token, checked by at() like GsmCache (I5 N2)

    def _w(self, s_mm: float) -> float:
        return self._w0 * (1.0 + abs(s_mm) / 100.0)

    def _xy(self, s_mm: float):
        w = self._w(s_mm)
        d = 8.0 * w / self._n
        ax = (np.arange(self._n) - self._n // 2) * d
        return ax[None, :], ax[:, None], d, w

    def at(self, s_mm: float, *, cancel=None) -> Field:
        self.calls.append(("at", s_mm))
        self._factory.query_tokens.append(cancel)
        self._factory.at_started.set()
        while not self._factory.at_gate.wait(0.005):  # a slow query (a GSM section: K²−1 replays)
            if any(tok is not None and tok.is_cancelled() for tok in (self._cancel, cancel)):
                raise CancelledError("gsm pipeline cancelled")
        if self._cancel is not None and self._cancel.is_cancelled():  # GsmCache checks its build token first
            raise CancelledError("gsm pipeline cancelled")
        x, y, d, w = self._xy(s_mm)
        u = np.exp(-(x * x + y * y) / (w * w)).astype(np.complex64)
        return Field(u, d, d, self._wl, 1.0, s_mm, "plane", None, None, IDENTITY_FRAME.translated_along_z(s_mm))

    def ideal_at(self, s_mm: float) -> np.ndarray:
        self.calls.append(("ideal_at", s_mm))
        x, y, _, w = self._xy(s_mm)
        return np.exp(-2.0 * (x * x + y * y) / (0.5 * w) ** 2)  # half the wave radius: tells them apart

    def medium_mask(self, s_mm: float) -> np.ndarray:
        self.calls.append(("medium_mask", s_mm))
        return np.zeros((self._n, self._n), dtype=np.bool_)

    def warnings_at(self, s_mm: float, *, cancel=None) -> list:
        self.calls.append(("warnings_at", s_mm))
        near_focus = [("near_caustic", "focus")] if abs(s_mm - 100.0) < 1.0 else []
        tier = self._factory.preview_warnings if self.is_preview else []
        return [*self._factory.warnings, *tier, *near_focus]

    def s_range(self) -> tuple[float, float]:
        return self._range


class _WarmCache(_FakeCache):
    """A cache with ``warm_interiors`` (PipelineCache, perf-cache 3648dec): blocks on ``factory.warm_gate``."""

    def warm_interiors(self, cancel=None) -> None:
        """Polls its token like an entry under ``wave.cancel.scope``, holding ``factory.gap_lock`` (a gap's gate)."""
        f = self._factory
        f.calls.append(("warm", self.is_preview))
        f.warm_started.set()
        with f.gap_lock:
            while not f.warm_gate.wait(0.005):
                if cancel is not None and cancel.is_cancelled():
                    f.calls.append(("warm_cancelled", self.is_preview))
                    return
                f.calls.append(("warm_poll",))
        f.calls.append(("warmed", self.is_preview))


class _FakePipeline:
    def __init__(self, factory: _FakeFactory, system, glass, source, grid, surface_model) -> None:
        self.factory, self.system, self.source, self.grid, self.surface_model = (
            factory, system, source, grid, surface_model,
        )  # fmt: skip

    def build_cache(self, cancel=None, preview: bool = False) -> FieldCache:
        f = self.factory
        f.tokens.append(cancel)
        f.builds.append(preview)
        f.started.set()
        gate = f.preview_gate if preview else f.full_gate
        while not gate.wait(0.005):
            if cancel is not None and cancel.is_cancelled():
                f.cancelled_builds += 1
                raise CancelledError("wave pipeline build cancelled")  # as the real pipeline (contract v1.8)
        if f.error is not None:
            raise f.error
        rng = f.s_range or (-1e3, vertex_s_mm(self.system)[-1])
        kind = _WarmCache if f.warm_gate is not None else _FakeCache
        return kind(self.source, self.grid, preview, rng, f, cancel)


class _FakeFactory:
    """``WavePipelineFactory`` recording every pipeline; gates let a test hold a build."""

    def __init__(self) -> None:
        self.pipelines: list[_FakePipeline] = []
        self.tokens: list = []
        self.builds: list[bool] = []  # the preview flag of every build_cache call
        self.calls: list = []
        self.started = threading.Event()
        self.preview_gate = threading.Event()
        self.full_gate = threading.Event()
        self.preview_gate.set()
        self.full_gate.set()
        self.error: Exception | None = None
        self.s_range: tuple[float, float] | None = None
        self.cancelled_builds = 0
        self.warnings: list = []
        self.preview_warnings: list = []
        self.at_gate = threading.Event()
        self.at_gate.set()
        self.at_started = threading.Event()
        self.query_tokens: list = []  # the per-query token of every at() (v1.12)
        self.warm_gate: threading.Event | None = None  # set: caches get warm_interiors (blocks until the gate)
        self.warm_started = threading.Event()
        self.gap_lock = threading.Lock()  # what a warm entry holds: a section query of that gap waits on it

    def __call__(self, system, glass, source, grid, surface_model="ray") -> WavePipeline:
        p = _FakePipeline(self, system, glass, source, grid, surface_model)
        self.pipelines.append(p)
        return p


# --- helpers ---------------------------------------------------------------------------------------


def _laser(wl: float = WL, w0: float = 1.0, waist: float = -50.0) -> LaserSource:
    return LaserSource(wl_um=wl, w0_mm=(w0, w0), waist_s_mm=waist, m2=(1.0, 1.0))


def _led(distance: float = 80.0) -> LedSource:
    return LedSource(
        emitter_mm=(0.1, 0.1),
        spectrum=Spectrum(center_um=0.53, fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=distance,
    )


def _thin_lens(f: float = 100.0, image: float = 200.0, object_mm: float = 100.0):
    return build_system(
        (
            make_surface(0, thickness=object_mm),
            paraxial_surface(1, f, image, aperture_radius_mm=10.0, is_stop=True),
            make_surface(2),
        ),
        wavelengths_um=(WL,),
        enpd_mm=8.0,
    )


def _wait_state(sess: Session, states: tuple[str, ...], gen: int | None = None) -> CacheStatus:
    deadline = time.monotonic() + WAIT_S
    while True:
        st = sess.cache_status()
        if st.state in states and (gen is None or st.generation == gen):
            return st
        assert time.monotonic() < deadline, f"cache stuck at {st}"
        time.sleep(0.002)


@pytest.fixture
def fake() -> _FakeFactory:
    return _FakeFactory()


@pytest.fixture
def sess(fake):
    s = Session(pipeline_factory=fake)
    yield s
    s.close()


@pytest.fixture
def lens_sess(sess):
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    _wait_state(sess, ("ready",), sess.generation)
    return sess


# --- construction and generations ------------------------------------------------------------------


def test_no_arg_constructor_satisfies_session_protocol():
    s = Session()
    try:
        assert isinstance(s, SessionProtocol)
        assert s.generation == 0
        assert s.system is None and s.source is None and s.zmx_defaults() is None
        assert s.cache_status() == CacheStatus(0, "idle", s.cache_status().message)
    finally:
        s.close()


def test_entrypoint_names_the_session_class():
    from optray.contracts.engine_api import ENTRYPOINTS

    mod, attr = ENTRYPOINTS["session"].split(":")
    assert mod == "optray.engine.session" and getattr(session_mod, attr) is Session


def test_every_setter_bumps_and_returns_a_strictly_increasing_generation(sess):
    gens = [
        sess.set_system(_thin_lens()),
        sess.set_source(_laser()),
        sess.set_grid(GridSpec(n=128, preview_n=64)),
        sess.set_surface_model("thin"),
        sess.set_object_distance(250.0),
        sess.rebuild_cache(),
    ]
    assert gens == list(range(1, 7))
    assert sess.generation == 6
    assert sess.open_lens(LA1131).ok
    assert sess.generation == 7  # never resets across open_lens


def test_failed_open_lens_keeps_state_and_generation(sess):
    sess.set_system(_thin_lens())
    gen, system = sess.generation, sess.system
    res = sess.open_lens(ZMX / "no_such_lens.zmx")
    assert not res.ok
    assert sess.generation == gen and sess.system is system


def test_stale_generation_is_never_submitted(sess, monkeypatch):
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    submitted: list[int] = []
    monkeypatch.setattr(sess._scheduler, "submit", lambda kind, generation, *a, **kw: submitted.append(generation))
    old = sess.set_source(_laser())
    new = sess.set_source(_laser(w0=2.0))
    assert submitted == [old, new]
    status = sess.cache_status()
    sess._schedule(old, None)  # a setter that lost the race schedules after the newer one was submitted
    assert submitted == [old, new]
    assert sess.cache_status() is status  # nor does it overwrite the newer generation's status
    with sess._cond:  # two newer generations bumped, none scheduled yet: older ones must not go out
        mid = sess._bump_locked()
        newest = sess._bump_locked()
    sess._schedule(new, None)
    sess._schedule(mid, None)
    assert submitted == [old, new]
    sess._schedule(newest, None)
    sess._schedule(newest, None)  # the same generation once only
    assert submitted == [old, new, newest]


def test_concurrent_setters_submit_only_increasing_generations(sess, monkeypatch):
    submitted: list[int] = []
    real_submit = sess._scheduler.submit

    def spy(kind, generation, fn, on_progress, **kw):
        submitted.append(generation)
        return real_submit(kind, generation, fn, on_progress, **kw)

    monkeypatch.setattr(sess._scheduler, "submit", spy)
    sess.set_system(_thin_lens())

    def hammer(k: int) -> None:
        for i in range(25):
            sess.set_source(_laser(w0=1.0 + 0.01 * (k * 25 + i)))

    threads = [threading.Thread(target=hammer, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert submitted == sorted(set(submitted))  # strictly increasing
    assert submitted[-1] == sess.generation
    _wait_state(sess, ("ready",), sess.generation)


# --- open_lens / SourceDefaults (AC-22 model) -------------------------------------------------------


def test_open_lens_seeds_defaults_and_a_laser_filling_the_entrance_pupil(sess):
    res = sess.open_lens(LA1131)
    assert res.ok, res.message
    system = sess.system
    d = sess.zmx_defaults()
    assert d.wl_um == system.wavelengths_um[system.primary_wl_index] == pytest.approx(0.5876)
    assert math.isinf(d.object_distance_mm)
    assert d.beam_diameter_mm == system.enpd_mm
    src = sess.source
    assert isinstance(src, LaserSource)
    assert src.wl_um == d.wl_um and src.w0_mm == (d.beam_diameter_mm / 2.0,) * 2 and src.m2 == (1.0, 1.0)
    assert src.waist_s_mm == 0.0  # the waist sits on the SURF 1 vertex
    assert sess.s_range()[0] == -10.0  # laser start s = min(waist, -10) (F-gui-7)
    assert sess.paraxial().wl_um == d.wl_um and math.isinf(sess.paraxial().object_distance_mm)


def test_open_lens_resets_source_and_object_distance(sess):
    sess.open_lens(LA1131)
    defaults = sess.zmx_defaults()
    sess.set_source(_laser(wl=1.064))
    sess.set_object_distance(500.0)
    assert sess.zmx_defaults() == defaults  # overrides never touch the defaults
    sess.open_lens(LA1131)
    assert sess.source.wl_um == defaults.wl_um
    assert math.isinf(sess.paraxial().object_distance_mm)


def test_set_system_seeds_a_default_source_only_when_none_is_set(sess):
    sess.set_system(_thin_lens())
    assert isinstance(sess.source, LaserSource) and sess.source.w0_mm == (4.0, 4.0)  # ENPD 8
    custom = _laser(w0=0.3)
    sess.set_source(custom)
    sess.set_system(_thin_lens(f=50.0))
    assert sess.source is custom
    assert sess.zmx_defaults().object_distance_mm == 100.0


def test_default_laser_without_enpd_uses_the_fallback_radius(sess):
    system = replace(_thin_lens(), enpd_mm=None)
    sess.set_system(system)
    assert sess.source.w0_mm == (session_mod.DEFAULT_W0_MM,) * 2
    assert sess.zmx_defaults().beam_diameter_mm is None


def test_led_and_point_sources_sync_the_object_distance_last_write_wins(sess):
    sess.set_system(_thin_lens())
    sess.set_source(_led(distance=80.0))
    assert sess.paraxial().object_distance_mm == 80.0
    sess.set_object_distance(120.0)
    assert sess.source.distance_mm == 120.0
    sess.set_source(PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=60.0, na=0.05))
    assert sess.paraxial().object_distance_mm == 60.0


def test_laser_keeps_its_waist_and_distance_drives_only_paraxial(sess):
    sess.set_system(_thin_lens())
    las = _laser(waist=-30.0)
    sess.set_source(las)
    sess.set_object_distance(300.0)
    assert sess.source is las
    p = sess.paraxial()
    assert p.object_distance_mm == 300.0
    assert p.image_s_mm == pytest.approx(1.0 / (1.0 / 100.0 - 1.0 / 300.0), rel=1e-9)  # thin lens at s = 0
    assert sess.system.surfaces[0].thickness == 100.0  # the system itself is unchanged


def test_paraxial_matches_cardinal_points_for_la1131_at_infinity(sess):
    sess.open_lens(LA1131)
    p = sess.paraxial()
    card = cardinal_points(sess.system, p.wl_um, default_glass_provider(), "y")
    assert p.image_s_mm == pytest.approx(card.hp_s_mm + card.efl_mm, abs=1e-9)
    assert p.magnification == 0.0


def test_lens_data_uses_session_wavelength_and_object_distance(sess):
    sess.open_lens(LA1131)
    sess.set_source(_laser(wl=1.064))
    sess.set_object_distance(400.0)
    view = sess.lens_data()
    assert len(view.rows) == len(sess.system.surfaces)
    assert view.rows[0].thickness_mm == 400.0
    assert view.paraxial.wl_um == 1.064
    assert view.rows[1].glass == "N-BK7" and view.rows[1].n_primary == pytest.approx(1.5066, abs=1e-3)


def test_queries_without_a_lens_are_value_errors(sess):
    for call in (sess.s_range, sess.paraxial, sess.lens_data, sess.side_view, lambda: sess.section_at(0.0)):
        with pytest.raises(ValueError, match="no lens"):
            call()


# --- cache rebuild ------------------------------------------------------------------------------


def test_rebuild_reports_preview_then_full_for_its_generation(sess, fake):
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    seen: list[CacheStatus] = []
    done = threading.Event()

    def on_status(st: CacheStatus) -> None:
        seen.append(st)
        if st.state == "ready":
            done.set()

    gen = sess.rebuild_cache(on_status)
    assert done.wait(WAIT_S)
    assert [s.state for s in seen] == ["building_preview", "preview_ready", "building_full", "ready"]
    assert {s.generation for s in seen} == {gen}
    assert sess.cache_status().state == "ready" and sess.cache_status().generation == gen
    p = fake.pipelines[-1]
    assert p.source == _laser() and p.surface_model == "ray" and p.grid == sess._grid


def test_setters_schedule_a_rebuild_with_the_new_inputs(sess, fake):
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    sess.set_grid(GridSpec(n=128, preview_n=64))
    gen = sess.set_surface_model("thin")
    _wait_state(sess, ("ready",), gen)
    p = fake.pipelines[-1]
    assert p.grid.n == 128 and p.surface_model == "thin"


def test_pipeline_gets_the_session_object_distance(sess, fake):
    sess.set_system(_thin_lens())
    gen = sess.set_source(_led(distance=80.0))
    assert sess.cache_status() == CacheStatus(gen, "idle", sess.cache_status().message)  # LED: no laser cache
    gen = sess.set_source(PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=60.0, na=0.05))
    _wait_state(sess, ("ready",), gen)
    assert fake.pipelines[-1].system.surfaces[0].thickness == 60.0


def test_new_generation_cancels_the_running_build(sess, fake):
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    fake.preview_gate.clear()
    fake.started.clear()
    sess.set_source(_laser())
    assert fake.started.wait(WAIT_S)
    token = fake.tokens[-1]
    gen = sess.set_source(_laser(w0=2.0))
    assert token.is_cancelled()
    fake.preview_gate.set()
    st = _wait_state(sess, ("ready",), gen)
    assert st.generation == gen
    assert fake.pipelines[-1].source.w0_mm == (2.0, 2.0)


def test_cancel_none_cancels_the_build(sess, fake):
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    fake.preview_gate.clear()
    fake.started.clear()
    gen = sess.set_source(_laser())
    assert fake.started.wait(WAIT_S)
    sess.cancel(None)
    _wait_state(sess, ("cancelled",), gen)
    with pytest.raises(RuntimeError, match="cancelled"):
        sess.section_at(0.0)


def test_failed_build_is_reported_and_section_raises(sess, fake):
    fake.error = ZeroDivisionError("bad grid")
    sess.set_system(_thin_lens())
    gen = sess.set_source(_laser())
    st = _wait_state(sess, ("failed",), gen)
    assert "ZeroDivisionError: bad grid" in st.message
    with pytest.raises(RuntimeError, match="bad grid"):
        sess.section_at(10.0)


def test_unresolvable_pipeline_entrypoint_fails_the_build_not_the_setter(monkeypatch):
    def resolve(key: str):
        assert key == "wave_pipeline"
        return importlib.import_module("optray.wave.no_such_pipeline").WavePipeline

    monkeypatch.setattr(session_mod, "_resolve", resolve)
    s = Session()
    try:
        s.set_system(_thin_lens())
        gen = s.set_source(_laser())
        st = _wait_state(s, ("failed",), gen)
        assert "ModuleNotFoundError" in st.message
    finally:
        s.close()


def test_dropping_the_session_cancels_its_build(fake):
    s = Session(pipeline_factory=fake)
    s.set_system(_thin_lens())
    _wait_state(s, ("ready",), s.generation)
    fake.preview_gate.clear()
    fake.started.clear()
    s.set_source(_laser())
    assert fake.started.wait(WAIT_S)
    token = fake.tokens[-1]
    del s
    gc.collect()
    assert token.is_cancelled()
    fake.preview_gate.set()


def test_close_is_idempotent_and_stops_scheduling(fake):
    s = Session(pipeline_factory=fake)
    s.set_system(_thin_lens())
    s.close()
    s.close()
    n = len(fake.pipelines)
    s.set_source(_laser())  # state still updates, nothing is scheduled
    time.sleep(0.05)
    assert len(fake.pipelines) == n  # no new build after close
    assert s.source == _laser()


# --- section_at ---------------------------------------------------------------------------------


def test_section_at_full_tier_after_ready(lens_sess, fake):
    res = lens_sess.section_at(50.0)
    assert not res.is_preview
    assert res.wave.shape == res.ideal.shape == res.medium_mask.shape == (512, 512)
    assert res.wave.dtype == np.float64 and res.medium_mask.dtype == np.bool_
    assert res.generation == lens_sess.generation and res.s_mm == 50.0 and res.warnings == ()
    w = 1.5  # fake radius at s = 50
    assert res.dx_mm == pytest.approx(8.0 * w / 512)
    assert res.radius_wave_mm == pytest.approx((w, w), rel=1e-3)
    assert res.radius_ideal_mm == pytest.approx((0.5 * w, 0.5 * w), rel=1e-3)
    assert res.frame == IDENTITY_FRAME.translated_along_z(50.0)


def test_section_at_preview_tier_and_full_before_it_exists(sess, fake):
    sess.set_system(_thin_lens())
    fake.full_gate.clear()
    gen = sess.set_source(_laser())
    _wait_state(sess, ("building_full",), gen)
    for tier in ("auto", "full", "preview"):
        res = sess.section_at(10.0, tier=tier)
        assert res.is_preview and res.wave.shape == (256, 256)
    fake.full_gate.set()
    _wait_state(sess, ("ready",), gen)
    assert sess.section_at(10.0, tier="preview").is_preview
    assert not sess.section_at(10.0, tier="auto").is_preview


def test_section_at_waits_for_the_preview_of_the_current_generation(sess, fake):
    sess.set_system(_thin_lens())
    fake.preview_gate.clear()
    gen = sess.set_source(_laser())
    threading.Timer(0.1, fake.preview_gate.set).start()
    res = sess.section_at(10.0)
    assert fake.preview_gate.is_set()  # it returned only after the preview could be built (ordering, not time)
    assert res.generation == gen  # the preview, or the full cache if it followed at once


def test_section_at_a_surface_s_is_passed_unchanged_post_surface_convention(lens_sess, fake):
    s_surface = vertex_s_mm(lens_sess.system)[1]  # the thin lens at s = 0
    fake.calls.clear()
    res = lens_sess.section_at(s_surface)
    assert res.s_mm == s_surface
    assert ("at", s_surface) in fake.calls and ("ideal_at", s_surface) in fake.calls
    assert ("medium_mask", s_surface) in fake.calls


def test_section_at_clamps_to_s_range_with_warning(lens_sess):
    lo, hi = lens_sess.s_range()
    res = lens_sess.section_at(hi + 5.0)
    assert res.s_mm == hi and ("s_clamped", S_CLAMPED_WARNING) in res.warnings
    res = lens_sess.section_at(lo - 1e3)
    assert res.s_mm == lo and ("s_clamped", S_CLAMPED_WARNING) in res.warnings


def test_section_at_appends_cache_warnings_after_s_clamped_without_duplicates(lens_sess, fake):
    proxy = ("proxy_glass", "proxy")
    fake.warnings[:] = [proxy, ("s_clamped", S_CLAMPED_WARNING), proxy]
    hi = lens_sess.s_range()[1]
    res = lens_sess.section_at(hi + 1.0)
    assert res.warnings == (("s_clamped", S_CLAMPED_WARNING), proxy)
    assert ("warnings_at", hi) in fake.calls  # asked at the clamped s
    fake.warnings[:] = [proxy, proxy]
    res = lens_sess.section_at(100.0)
    assert res.warnings == (proxy, ("near_caustic", "focus"))  # in range: only the cache's, deduplicated


def test_section_at_also_clamps_to_the_cache_range(sess, fake):
    fake.s_range = (-20.0, 150.0)
    sess.set_system(_thin_lens())
    gen = sess.set_source(_laser())
    _wait_state(sess, ("ready",), gen)
    assert sess.s_range() == (-50.0, 200.0)
    res = sess.section_at(180.0)
    assert res.s_mm == 150.0 and res.warnings == (("s_clamped", S_CLAMPED_WARNING),)


def test_dark_section_gets_nan_radii_not_an_error(lens_sess, monkeypatch):
    cache = lens_sess._full
    monkeypatch.setattr(cache, "ideal_at", lambda s: np.zeros((512, 512)))
    res = lens_sess.section_at(10.0)
    assert all(math.isnan(r) for r in res.radius_ideal_mm)


def test_led_source_has_no_section_cache(sess):
    sess.set_system(_thin_lens())
    sess.set_source(_led())
    with pytest.raises(ValueError, match="LED"):
        sess.section_at(10.0)


# --- s_range and side view ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "start"),
    [(_laser(waist=-50.0), -50.0), (_laser(waist=-3.0), -10.0), (_led(80.0), -80.0), (PlaneWaveSource(WL, 5.0), -40.0)],
)
def test_s_range_follows_the_source_plane_rule(sess, source, start):
    sess.set_system(_thin_lens())
    sess.set_source(source)
    assert sess.s_range() == (start, 200.0)
    assert sess.side_view().s_range == sess.s_range()


def test_side_view_carries_generation_and_rejects_even_meridional_fans(sess):
    sess.open_lens(LA1131)
    sv = sess.side_view()
    assert sv.generation == sess.generation
    assert sv.ray_valid.all() and sv.ray_paths.shape == (11, len(sess.system.surfaces), 3)
    with pytest.raises(ValueError, match="odd n_rays"):
        sess.side_view(n_rays=10)
    with pytest.raises(ValueError):
        sess.side_view(n_rays=3, fields=((0.0, 90.0),))


def test_side_view_uses_the_session_object_distance(sess):
    sess.open_lens(LA1131)
    sess.set_source(_led(distance=150.0))
    sv = sess.side_view(n_rays=5)
    assert sv.vertex_s_mm[0] == -150.0
    assert np.allclose(sv.ray_paths[:, 0, 2], -150.0)  # every ray starts on the LED
    assert sv.envelope is None


def test_laser_envelope_matches_an_independent_gaussian_q_trace(sess):
    f, w0 = 100.0, 1.0
    sess.set_system(_thin_lens(f=f, image=200.0))
    sess.set_source(_laser(w0=w0, waist=0.0))  # waist on the lens
    env = sess.side_view().envelope
    assert env is not None and env.s_mm.size >= ENVELOPE_MIN_SAMPLES
    assert env.s_mm[0] == sess.s_range()[0] and env.s_mm[-1] == sess.s_range()[1]
    lam = WL * 1e-3
    zr = math.pi * w0 * w0 / lam

    def w_oracle(s: float) -> float:
        q = complex(s, zr) if s < 0.0 else 1.0 / (1.0 / complex(0.0, zr) - 1.0 / f) + s
        return math.sqrt(-lam / (math.pi * (1.0 / q).imag))

    for k in range(0, env.s_mm.size, 37):
        s = float(env.s_mm[k])
        assert env.w_x_mm[k] == pytest.approx(w_oracle(s), rel=1e-9)
        assert env.w_y_mm[k] == pytest.approx(w_oracle(s), rel=1e-9)
    w_focus = lam * f / (math.pi * w0) / math.sqrt(1.0 + (f / zr) ** 2)
    s_focus = f / (1.0 + (f / zr) ** 2)
    _, wy = session_mod.laser_envelope(sess.system, default_glass_provider(), sess.source, np.array([s_focus]))
    assert float(wy[0]) == pytest.approx(w_focus, rel=1e-9)
    assert float(env.w_y_mm.min()) >= w_focus


def test_anamorphic_laser_envelope_has_separate_axes(sess):
    sess.set_system(_thin_lens())
    sess.set_source(LaserSource(wl_um=WL, w0_mm=(1.0, 0.5), waist_s_mm=-20.0, m2=(1.0, 2.0)))
    env = sess.side_view().envelope
    k = int(np.searchsorted(env.s_mm, -20.0))
    assert env.w_x_mm[k] == pytest.approx(1.0, rel=1e-3)
    assert env.w_y_mm[k] == pytest.approx(0.5, rel=1e-3)


# --- W5 placeholders, cancel, close --------------------------------------------------------------


# --- I4 R3 fixes ------------------------------------------------------------------------------------


def test_set_object_distance_rejects_nan(sess):
    sess.set_system(_thin_lens())
    gen = sess.generation
    with pytest.raises(ValueError, match="NaN"):
        sess.set_object_distance(math.nan)
    assert sess.generation == gen and sess.paraxial().object_distance_mm == 100.0
    sess.set_object_distance(math.inf)  # an object at infinity stays allowed
    assert math.isinf(sess.paraxial().object_distance_mm)


def test_cancelled_build_raising_cancelled_error_ends_cancelled(sess, fake):
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    fake.preview_gate.clear()
    fake.started.clear()
    gen = sess.set_source(_laser())
    assert fake.started.wait(WAIT_S)
    sess.cancel(None)
    assert _wait_state(sess, ("cancelled", "failed"), gen).state == "cancelled"
    deadline = time.monotonic() + WAIT_S
    while fake.cancelled_builds == 0:  # the pipeline's CancelledError arrives after the terminal update
        assert time.monotonic() < deadline
        time.sleep(0.005)
    time.sleep(0.05)
    assert sess.cache_status().state == "cancelled"


def test_terminal_update_with_both_flags_is_cancelled(sess):
    """The worker's CancelledError can reach the scheduler's terminal first: cancelled and failed both set."""
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    gen = sess.generation
    upd = ProgressUpdate(
        "cache", gen, 0.3, 0, 0, None, 0.0, 0.0, True, True,
        cancelled=True, failed=True, message="error: CancelledError: wave pipeline build cancelled",
    )  # fmt: skip
    session_mod._on_cache_update(session_mod.weakref.ref(sess), gen, None, time.perf_counter(), upd)
    assert sess.cache_status().state == "cancelled"


def test_cancel_between_token_check_and_publish_does_not_leave_a_building_status(sess, fake, monkeypatch):
    """Fixed interleaving (I4 R3 MEDIUM-1): cancel(None) lands after the job's token check and before it
    publishes preview_ready; the job then publishes preview_ready and building_full. The status must stay
    cancelled instead of sticking at building_full with no job running."""
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    real_publish = session_mod._publish
    fired: list[int] = []

    def publish(ref, status, on_status, cache=None, preview=False, token=None):
        if status.state == "preview_ready" and not fired:
            fired.append(status.generation)
            sess.cancel(None)  # the terminal "cancelled" is delivered on this thread before we publish
        return real_publish(ref, status, on_status, cache, preview, token)

    monkeypatch.setattr(session_mod, "_publish", publish)
    fake.full_gate.clear()  # if the job went on, its full build would see the cancelled token and raise
    gen = sess.set_source(_laser())
    deadline = time.monotonic() + WAIT_S
    while not fired:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    sess.close()  # waits for the job to return: nothing publishes after this
    assert fired == [gen]
    st = sess.cache_status()
    assert st.generation == gen and st.state == "cancelled", st


def test_section_results_are_shared_per_generation_cache_and_s(lens_sess, fake):
    fake.calls.clear()
    a = lens_sess.section_at(20.0)
    b = lens_sess.section_at(20.0)
    assert b.wave is a.wave  # the second panel gets the first panel's computation
    assert [c for c in fake.calls if c[0] == "at"] == [("at", 20.0)]
    assert not a.wave.flags.writeable and not a.ideal.flags.writeable and not a.medium_mask.flags.writeable
    assert lens_sess.section_at(21.0) is not a
    assert lens_sess.section_at(20.0, tier="preview") is not a  # another cache, another result
    gen = lens_sess.rebuild_cache()
    _wait_state(lens_sess, ("ready",), gen)
    c = lens_sess.section_at(20.0)
    assert c is not a and c.generation == gen


def test_session_s_range_equals_the_real_pipeline_cache_range():
    """The session and pipeline lead rules are separate constants (I4 R3 LOW-4): pin them together."""
    s = Session()
    try:
        s.set_grid(GridSpec(n=64, preview_n=64, auto_promote=False))
        s.set_system(_thin_lens())
        for src in (_laser(waist=-3.0), _laser(waist=-50.0), PlaneWaveSource(WL, 5.0),
                    PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=60.0, na=0.02)):  # fmt: skip
            gen = s.set_source(src)
            st = _wait_state(s, ("preview_ready", "building_full", "ready", "failed"), gen)
            assert st.state != "failed", st.message
            served = s._full if s._full is not None else s._preview  # preview_n == n: one (full) build
            assert served.s_range() == pytest.approx(s.s_range(), abs=1e-12), src
    finally:
        s.close()


# --- GUI panels never block on the build (I4 R3 HIGH-1) --------------------------------------------


def test_panels_never_block_while_building_and_recover_when_ready(qtbot, fake):
    """Structural (no wall clock in the default run): while the preview builds, the panels never call
    ``section_at``; once a cache is servable they call it, and it never waits on the session's condition (the
    only blocking path), on the GUI thread or anywhere else."""
    from optray.gui.profile_view import ProfileView
    from optray.gui.section_view import SectionView

    s = Session(pipeline_factory=fake)
    try:
        s.set_system(_thin_lens())
        _wait_state(s, ("ready",), s.generation)
        fake.preview_gate.clear()
        fake.full_gate.clear()
        gen = s.set_source(_laser(w0=2.0))
        sv, pv = SectionView(parent=None), ProfileView(parent=None)
        qtbot.addWidget(sv)
        qtbot.addWidget(pv)
        calls: list[str] = []
        waits: list[str] = []
        real_section_at, real_wait = s.section_at, s._cond.wait

        def section_at(*args, **kwargs):
            calls.append(s.cache_status().state)
            return real_section_at(*args, **kwargs)

        def wait(*args, **kwargs):
            waits.append(threading.current_thread().name)
            return real_wait(*args, **kwargs)

        s.section_at, s._cond.wait = section_at, wait  # type: ignore[method-assign]
        sv.set_session(s)
        pv.set_session(s)
        sv.set_current_s(20.0)
        pv.set_current_s(20.0)
        for _ in range(3):  # what the poll timers do while the preview is building
            sv.refresh()
            pv.refresh()
        assert calls == []  # building, nothing servable: no section_at at all
        assert sv._poll_timer.isActive() and pv._poll_timer.isActive()  # they keep polling to recover
        fake.preview_gate.set()
        _wait_state(s, ("building_full",), gen)
        for _ in range(3):  # the preview is served (computed once, then shared)
            sv.refresh()
            pv.refresh()
        assert calls and set(calls) <= {"preview_ready", "building_full"}
        assert waits == []  # section_at never waited: it found the preview at once
        fake.full_gate.set()

        def shows_full() -> bool:
            r1, r2 = sv._result, pv.result()
            return all(r is not None and r.generation == gen and not r.is_preview for r in (r1, r2))

        qtbot.waitUntil(shows_full, timeout=5000)
    finally:
        s.close()


def test_panels_recover_after_a_section_timeout(qtbot, fake, monkeypatch):
    """A TimeoutError/RuntimeError from section_at shows a message but keeps the poll timer running."""
    from optray.gui.profile_view import ProfileView
    from optray.gui.section_view import SectionView

    s = Session(pipeline_factory=fake)
    try:
        s.set_system(_thin_lens())
        gen = s.set_source(_laser())
        _wait_state(s, ("ready",), gen)
        real = s.section_at
        failures = [TimeoutError("slow"), RuntimeError("raced"), TimeoutError("slow"), RuntimeError("raced")]

        def flaky(s_mm, **kw):
            if failures:
                raise failures.pop(0)
            return real(s_mm, **kw)

        monkeypatch.setattr(s, "section_at", flaky)
        sv, pv = SectionView(parent=None), ProfileView(parent=None)
        qtbot.addWidget(sv)
        qtbot.addWidget(pv)
        sv.set_session(s)
        pv.set_session(s)
        qtbot.waitUntil(lambda: sv._result is not None and pv.result() is not None, timeout=5000)
        assert not sv._result.is_preview and not pv.result().is_preview
    finally:
        s.close()


# --- W5: progressive LED / mask jobs, GSM routing, section_real ----------------------------------------------


class _FakeAcc:
    """``ProgressiveAccumulator`` stand-in: image = n_done everywhere."""

    def __init__(self, n_done: int, n_total: int, preview: bool, n: int) -> None:
        self.n_done, self.n_total, self.is_preview = n_done, n_total, preview
        self.dx_mm = self.dy_mm = 0.01
        self.warnings = [("nyquist", "fake")] if not preview else []
        self._img = np.full((n, n), float(n_done))

    @property
    def progress(self) -> float:
        return self.n_done / self.n_total

    def add(self, intensity, weight: float = 1.0) -> None:
        raise AssertionError("the session never adds to an accumulator")

    def image(self) -> np.ndarray:
        return self._img


class _FakeProgressive:
    """``led_section_iter`` and ``image_mask`` fakes: one 4² preview, then three 8² full batches."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.tokens: list = []
        self.gate = threading.Event()
        self.gate.set()
        self.error: Exception | None = None

    def led(self, system, glass, led, s_mm, grid, patches=LED_PATCHES_DEFAULT, *, cancel=None):
        self.calls.append(("led", system, led, s_mm, grid, patches))
        self.tokens.append(cancel)
        return self._iter(cancel)

    def mask(self, system, glass, source, mask, out_s_mm, grid, cancel, *, n_points=None):
        self.calls.append(("mask", system, source, mask, out_s_mm, grid, n_points))
        self.tokens.append(cancel)
        return self._iter(cancel)

    def _iter(self, cancel):
        yield _FakeAcc(1, 1, True, 4)
        for k in range(1, 4):
            while not self.gate.wait(0.005):
                if cancel is not None and cancel.is_cancelled():
                    raise CancelledError("fake cancelled")
            if self.error is not None:
                raise self.error
            yield _FakeAcc(k, 3, False, 8)


class _Sink:
    def __init__(self) -> None:
        self.updates: list[ProgressUpdate] = []
        self.done = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, upd: ProgressUpdate) -> None:
        with self._lock:
            self.updates.append(upd)
        if upd.done:
            self.done.set()

    def last(self) -> ProgressUpdate:
        with self._lock:
            return self.updates[-1]


@pytest.fixture
def prog() -> _FakeProgressive:
    return _FakeProgressive()


@pytest.fixture
def w5_sess(fake, prog):
    gsm = _FakeFactory()
    s = Session(pipeline_factory=fake, gsm_factory=gsm, led_section_iter=prog.led, image_mask=prog.mask)
    s.gsm_fake = gsm  # test handle
    s.set_system(_thin_lens())
    yield s
    s.close()


def test_led_section_job_streams_preview_then_full_without_bumping(w5_sess, prog):
    w5_sess.set_source(_led(distance=80.0))
    gen = w5_sess.generation
    sink = _Sink()
    assert w5_sess.start_led_section(10.0, sink) == gen
    assert w5_sess.generation == gen  # start_* never bumps (F-mock-7)
    assert sink.done.wait(WAIT_S)
    ups = sink.updates
    images = [u for u in ups if u.image is not None]
    assert images[0].is_preview and images[0].image.shape == (4, 4)  # preview first
    last = sink.last()
    assert last.done and not last.cancelled and not last.failed and not last.is_preview
    assert last.progress == 1.0 and last.image.shape == (8, 8) and last.image[0, 0] == 3.0
    assert {u.kind for u in ups} == {"led"} and {u.generation for u in ups} == {gen}
    (_, system, led, s, grid, patches) = prog.calls[0]
    assert system.surfaces[0].thickness == 80.0 and led == w5_sess.source  # D12 copy of the system
    assert (s, grid, patches) == (10.0, w5_sess._grid, LED_PATCHES_DEFAULT)


def test_led_section_needs_an_led_source(w5_sess):
    w5_sess.set_source(_laser())
    with pytest.raises(ValueError, match="LED"):
        w5_sess.start_led_section(10.0, _Sink())


def test_mask_imaging_job_passes_n_points(w5_sess, prog):
    w5_sess.set_source(_laser())
    mask = Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01)
    sink = _Sink()
    gen = w5_sess.start_mask_imaging(mask, 150.0, sink)
    assert gen == w5_sess.generation and sink.done.wait(WAIT_S)
    assert sink.last().kind == "mask" and not sink.last().cancelled
    assert prog.calls[-1][2:] == (w5_sess.source, mask, 150.0, w5_sess._grid, ABBE_POINTS_DEFAULT)
    sink = _Sink()
    w5_sess.start_mask_imaging(mask, 150.0, sink, n_points=37)
    assert sink.done.wait(WAIT_S) and prog.calls[-1][-1] == 37


def test_a_new_led_job_supersedes_only_the_previous_led_job(w5_sess, prog):
    w5_sess.set_source(_led())
    prog.gate.clear()
    led_a, mask_m, led_b = _Sink(), _Sink(), _Sink()
    w5_sess.start_led_section(10.0, led_a)
    w5_sess.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, mask_m)
    w5_sess.start_led_section(20.0, led_b)
    assert led_a.done.wait(WAIT_S) and led_a.last().cancelled
    assert not mask_m.done.is_set() and not led_b.done.is_set()
    prog.gate.set()
    assert led_b.done.wait(WAIT_S) and mask_m.done.wait(WAIT_S)
    assert not led_b.last().cancelled and not mask_m.last().cancelled


def test_setters_and_cancel_stop_progressive_jobs(w5_sess, prog):
    w5_sess.set_source(_led())
    prog.gate.clear()
    first = _Sink()
    w5_sess.start_led_section(10.0, first)
    w5_sess.set_grid(GridSpec(n=128, preview_n=64))  # a new generation cancels older background jobs
    assert first.done.wait(WAIT_S) and first.last().cancelled
    second = _Sink()
    gen = w5_sess.start_led_section(10.0, second)
    w5_sess.cancel(gen)
    assert second.done.wait(WAIT_S) and second.last().cancelled
    assert all(tok.is_cancelled() for tok in prog.tokens)


def test_progressive_job_error_is_a_failed_terminal(w5_sess, prog):
    w5_sess.set_source(_led())
    prog.error = ZeroDivisionError("bad patch")
    sink = _Sink()
    w5_sess.start_led_section(10.0, sink)
    assert sink.done.wait(WAIT_S)
    last = sink.last()
    assert last.failed and "ZeroDivisionError: bad patch" in last.message


def test_m2_laser_builds_through_the_gsm_pipeline(w5_sess, fake):
    n_plain = len(fake.pipelines)
    gen = w5_sess.set_source(LaserSource(wl_um=WL, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(1.3, 1.0)))
    _wait_state(w5_sess, ("ready",), gen)
    assert len(fake.pipelines) == n_plain and w5_sess.gsm_fake.pipelines[-1].source.m2 == (1.3, 1.0)
    gen = w5_sess.set_source(_laser())  # M² = (1, 1): the plain wave pipeline
    _wait_state(w5_sess, ("ready",), gen)
    assert len(fake.pipelines) == n_plain + 1 and len(w5_sess.gsm_fake.pipelines) == 1


def test_section_at_is_built_by_section_real(lens_sess, monkeypatch):
    calls = []
    real = session_mod.build_section

    def spy(cache, s_req, s_range, generation, tier="auto", *, cancel=None):
        calls.append((cache, s_req, s_range, generation, tier, type(cancel)))
        return real(cache, s_req, s_range, generation, tier, cancel=cancel)

    monkeypatch.setattr(session_mod, "build_section", spy)
    res = lens_sess.section_at(12.0, tier="full")
    want = (lens_sess._full, 12.0, lens_sess.s_range(), lens_sess.generation, "full", session_mod.Token)
    assert calls == [want]  # with the query's own token (v1.12)
    assert res.s_mm == 12.0 and not res.wave.flags.writeable and not res.ideal.flags.writeable


# --- I5 R3a fixes ----------------------------------------------------------------------------------


def test_cancel_of_a_generation_spares_its_laser_cache_build(w5_sess, fake, prog):
    """H1: cancel(gen) is the background work of gen (mask/LED); the same generation's cache build lives."""
    fake.full_gate.clear()
    gen = w5_sess.set_source(_laser())
    _wait_state(w5_sess, ("building_full",), gen)
    prog.gate.clear()
    sink = _Sink()
    w5_sess.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, sink)
    w5_sess.cancel(gen)
    assert sink.done.wait(WAIT_S) and sink.last().cancelled
    fake.full_gate.set()
    assert _wait_state(w5_sess, ("ready", "cancelled"), gen).state == "ready"
    assert not w5_sess.section_at(20.0).is_preview


def test_stale_progressive_submit_never_cancels_the_newer_job(w5_sess, prog):
    """M2: a start that snapshotted an older generation and submits late is a no-op (cancelled terminal)."""
    w5_sess.set_source(_led())
    old = w5_sess.generation
    w5_sess.set_source(_led(distance=90.0))
    prog.gate.clear()
    new_sink, old_sink = _Sink(), _Sink()
    new = w5_sess.start_led_section(10.0, new_sink)
    assert new > old
    w5_sess._start_progressive("led", old, lambda tok: prog.led(None, None, None, 0.0, None, cancel=tok), old_sink)
    assert old_sink.done.wait(WAIT_S)
    assert old_sink.last().cancelled and old_sink.last().generation == old
    assert not new_sink.done.is_set()  # the newer job was not superseded by the stale submit
    prog.gate.set()
    assert new_sink.done.wait(WAIT_S) and not new_sink.last().cancelled


def test_progressive_updates_carry_the_accumulator_warnings(w5_sess):
    w5_sess.set_source(_led())
    sink = _Sink()
    w5_sess.start_led_section(10.0, sink)
    assert sink.done.wait(WAIT_S)
    assert ("nyquist", "fake") in sink.last().warnings  # forwarded by progressive_real, kept by the scheduler


def test_progressive_and_gsm_entrypoints_resolve_lazily_inside_the_job(fake, monkeypatch):
    real_resolve = session_mod._resolve

    def resolve(key: str):
        if key in ("led_section_iter", "image_mask", "gsm_pipeline"):
            return importlib.import_module(f"optray.no_such_{key}").fn
        return real_resolve(key)

    monkeypatch.setattr(session_mod, "_resolve", resolve)
    s = Session(pipeline_factory=fake)
    try:
        s.set_system(_thin_lens())
        s.set_source(_led())
        led = _Sink()
        s.start_led_section(10.0, led)  # no raise at the call: resolved in the job
        mask = _Sink()
        s.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, mask)
        for sink in (led, mask):
            assert sink.done.wait(WAIT_S) and sink.last().failed
            assert "ModuleNotFoundError" in sink.last().message
        gen = s.set_source(LaserSource(wl_um=WL, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(1.5, 1.5)))
        st = _wait_state(s, ("failed",), gen)
        assert "ModuleNotFoundError" in st.message
    finally:
        s.close()


def test_led_section_rejects_nan_and_clamps_s_like_section_at(w5_sess, prog):
    w5_sess.set_source(_led())
    with pytest.raises(ValueError, match="NaN"):
        w5_sess.start_led_section(math.nan, _Sink())
    lo, hi = w5_sess.s_range()
    for s_req, s_used in ((hi + 50.0, hi), (lo - 50.0, lo)):
        sink = _Sink()
        w5_sess.start_led_section(s_req, sink)
        assert sink.done.wait(WAIT_S)
        assert prog.calls[-1][3] == s_used
        assert all(("s_clamped", S_CLAMPED_WARNING) in u.warnings for u in sink.updates)  # from the first on


def test_mask_image_plane_is_not_clamped_to_the_side_view_range(w5_sess, prog):
    """The image of a finite-conjugate mask lies past the ZMX's last surface (s_range ends there), so the
    observation plane goes to the imager unchanged (the cache extrapolates along the last free segment);
    only a non-finite plane is rejected."""
    w5_sess.set_source(_laser())
    mask = Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            w5_sess.start_mask_imaging(mask, bad, _Sink())
    hi = w5_sess.s_range()[1]
    sink = _Sink()
    w5_sess.start_mask_imaging(mask, hi + 80.0, sink)
    assert sink.done.wait(WAIT_S)
    assert prog.calls[-1][4] == hi + 80.0
    assert not any(code == "s_clamped" for u in sink.updates for code, _ in u.warnings)


def test_lru_hits_are_copies_sharing_the_read_only_arrays(lens_sess, fake):
    """L4: a panel may not change another panel's result; the arrays are shared read-only."""
    a = lens_sess.section_at(20.0)
    a.s_mm, a.warnings = -1.0, (("near_caustic", "mutated"),)
    b = lens_sess.section_at(20.0)
    assert b is not a and b.s_mm == 20.0 and b.warnings == ()
    assert b.wave is a.wave and not b.wave.flags.writeable
    assert [c for c in fake.calls if c[0] == "at"] == [("at", 20.0)]  # still one computation


def test_mask_imaging_of_an_m2_laser_warns_that_m2_is_not_modelled(w5_sess):
    """L5: the imager's illumination is coherent; an M² ≠ 1 laser must not be silently coherent."""
    w5_sess.set_source(LaserSource(wl_um=WL, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(1.4, 1.0)))
    sink = _Sink()
    w5_sess.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, sink)
    assert sink.done.wait(WAIT_S)
    assert session_mod.M2_NOT_MODELLED_WARNING in sink.last().warnings
    sink = _Sink()
    w5_sess.set_source(_laser())
    w5_sess.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, sink)
    assert sink.done.wait(WAIT_S)
    assert session_mod.M2_NOT_MODELLED_WARNING not in sink.last().warnings


def test_a_sink_may_start_a_job_from_a_terminal_delivered_inside_a_start(w5_sess, prog):
    """The superseded job's cancelled terminal is delivered on the starting thread, inside the submit lock;
    a sink that starts another job from it must not deadlock (the lock is re-entrant)."""
    w5_sess.set_source(_led())
    prog.gate.clear()
    restarted = _Sink()
    mask = Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01)

    def first(upd: ProgressUpdate) -> None:
        if upd.done and upd.cancelled and not restarted.updates:
            w5_sess.start_mask_imaging(mask, 150.0, restarted)

    w5_sess.start_led_section(10.0, first)
    t = threading.Thread(target=w5_sess.start_led_section, args=(20.0, _Sink()), daemon=True)
    t.start()
    t.join(WAIT_S)
    assert not t.is_alive(), "start_led_section deadlocked in a re-entrant start"
    prog.gate.set()
    assert restarted.done.wait(WAIT_S) and not restarted.last().cancelled


# --- W6 perf-session: rebuild clock, pre-import, section cancel, layering ---------------------------------


def test_a_grid_with_preview_n_equal_to_n_builds_once(sess, fake):
    """A11: ``preview_n == n`` builds the full tier once (no second build of the same grid); it serves every
    tier, and the status goes from building_preview straight to ready (the rebuild clock's preview event)."""
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    sess.set_grid(GridSpec(n=64, preview_n=64))
    _wait_state(sess, ("ready",), sess.generation)
    seen: list[str] = []
    done = threading.Event()

    def on_status(st: CacheStatus) -> None:
        seen.append(st.state)
        if st.state == "ready":
            done.set()

    n_builds = len(fake.builds)
    sess.rebuild_cache(on_status)
    assert done.wait(WAIT_S)
    assert seen == ["building_preview", "ready"]
    assert fake.builds[n_builds:] == [False]  # one build, the full tier
    for tier in ("auto", "preview", "full"):
        res = sess.section_at(10.0, tier=tier)
        assert not res.is_preview and res.wave.shape == (64, 64)


def test_a_warned_preview_is_followed_by_the_full_tier_whose_warnings_replace_it(sess, fake):
    """I5 R3d: the preview carries its warnings; the full tier always follows and its section drops them."""
    fake.preview_warnings = [("nyquist", "preview tier")]
    fake.full_gate.clear()
    sess.set_system(_thin_lens())
    gen = sess.set_source(_laser())
    _wait_state(sess, ("building_full",), gen)
    assert ("nyquist", "preview tier") in sess.section_at(10.0).warnings
    fake.full_gate.set()
    _wait_state(sess, ("ready",), gen)
    assert sess.section_at(10.0).warnings == ()


@pytest.mark.parametrize("action", ["set_source", "close"])
def test_dropping_the_caches_cancels_an_in_flight_section(lens_sess, fake, action):
    """I5 N2: a GSM section is K²−1 replays that check the build token. The session keeps the token of the
    caches it serves and sets it when it drops them (new generation, close), so a stale query stops with a
    RuntimeError (the panels keep polling) instead of running to the end."""
    fake.at_gate.clear()
    fake.at_started.clear()
    errors: list[Exception] = []

    def query() -> None:
        try:
            lens_sess.section_at(30.0)
        except Exception as exc:  # noqa: BLE001 - recorded for the assert
            errors.append(exc)

    t = threading.Thread(target=query, daemon=True)
    t.start()
    assert fake.at_started.wait(WAIT_S)
    if action == "close":
        lens_sess.close()
    else:
        lens_sess.set_source(_laser(w0=2.0))
    t.join(WAIT_S)
    assert not t.is_alive(), "the stale section ran on"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError) and "cancelled" in str(errors[0])
    fake.at_gate.set()
    if action == "set_source":
        gen = lens_sess.generation
        _wait_state(lens_sess, ("ready",), gen)
        assert lens_sess.section_at(30.0).generation == gen  # the new caches' token is untouched


def test_a_section_cancelled_inside_the_cache_without_a_drop_is_not_relabelled(lens_sess, monkeypatch):
    """Only a query whose caches were dropped becomes a RuntimeError; any other CancelledError passes through."""

    def boom(*args, **kwargs):
        raise CancelledError("from elsewhere")

    monkeypatch.setattr(session_mod, "build_section", boom)
    with pytest.raises(CancelledError, match="from elsewhere"):
        lens_sess.section_at(10.0)


def test_set_system_preimports_the_lazy_engine_modules_off_the_calling_thread(fake, monkeypatch):
    """prof-led C3: the first job would import the pipeline modules (+0.28 s cold). ``set_system`` imports them
    on a daemon thread, once per session; an import error is left for the job that needs the module."""
    seen: list[tuple[str, bool]] = []
    last = threading.Event()

    def spy(name: str):
        seen.append((name, threading.current_thread() is threading.main_thread()))
        if name == session_mod.PREIMPORT_MODULES[-1]:
            last.set()
        raise ImportError(f"no {name} here")

    monkeypatch.setattr(session_mod, "_import_module", spy)
    s = Session(pipeline_factory=fake)
    try:
        s.set_system(_thin_lens())
        assert last.wait(WAIT_S)
        s._preimport_thread.join(WAIT_S)
        assert [name for name, _ in seen] == list(session_mod.PREIMPORT_MODULES)
        assert not any(on_main for _, on_main in seen)
        first = s._preimport_thread
        s.set_system(_thin_lens())
        assert s.open_lens(LA1131).ok
        assert s._preimport_thread is first and len(seen) == len(session_mod.PREIMPORT_MODULES)
        assert _wait_state(s, ("ready",), s.generation).state == "ready"  # the fake factory is unaffected
    finally:
        s.close()


def test_open_lens_also_preimports(fake, monkeypatch):
    names: list[str] = []
    monkeypatch.setattr(session_mod, "_import_module", names.append)
    s = Session(pipeline_factory=fake)
    try:
        assert s.open_lens(LA1131).ok
        s._preimport_thread.join(WAIT_S)
        assert names == list(session_mod.PREIMPORT_MODULES)
    finally:
        s.close()


def test_preimport_covers_the_lazily_resolved_job_entrypoints():
    lazy = ("wave_pipeline", "gsm_pipeline", "led_section_iter", "image_mask", "resample_to_grid")
    keys = [*lazy, *(k for k in ENTRYPOINTS if k.startswith(("propagator.", "surface_op.")))]
    assert {ENTRYPOINTS[k].split(":")[0] for k in keys} <= set(session_mod.PREIMPORT_MODULES)
    assert session_mod.PREIMPORT_MODULES[0] == ENTRYPOINTS["wave_pipeline"].split(":")[0]  # the build's first


def test_session_takes_start_s_from_the_trace_layer_not_the_gui():
    """I4 R2 #11: the s-range rule lives in ``trace.source_start``; the engine does not reach into gui.adapters
    for it."""
    from optray.trace import source_start

    src = inspect.getsource(session_mod)
    assert "from optray.trace.source_start import MIN_LEAD_MM, start_s" in src
    assert "side_view_real import build_side_view, start_s" not in src
    assert session_mod.start_s is source_start.start_s


def test_panels_survive_a_section_cancelled_by_a_new_generation_and_show_the_new_one(qtbot, fake):
    """I5 N2 + lead Q2 (i): a query cancelled under a panel ends as a RuntimeError (a non-blocking message,
    polling goes on), never as a hang, and the panels then show the new generation."""
    from optray.gui.profile_view import ProfileView
    from optray.gui.section_view import SectionView

    s = Session(pipeline_factory=fake)
    try:
        s.set_system(_thin_lens())
        _wait_state(s, ("ready",), s.set_source(_laser()))
        fake.at_gate.clear()
        fake.at_started.clear()
        new_gen: list[int] = []

        def change_source() -> None:  # the setter lands while the GUI thread is inside the slow query
            assert fake.at_started.wait(WAIT_S)
            new_gen.append(s.set_source(_laser(w0=2.0)))
            fake.at_gate.set()

        t = threading.Thread(target=change_source, daemon=True)
        t.start()
        sv, pv = SectionView(parent=None), ProfileView(parent=None)
        qtbot.addWidget(sv)
        qtbot.addWidget(pv)
        t0 = time.perf_counter()
        sv.set_session(s)
        pv.set_session(s)
        t.join(WAIT_S)
        assert time.perf_counter() - t0 < WAIT_S and new_gen
        qtbot.waitUntil(
            lambda: sv._result is not None and pv.result() is not None and sv._result.generation == new_gen[0]
            and pv.result().generation == new_gen[0],
            timeout=5000,
        )  # fmt: skip
    finally:
        s.close()


def _gsm_laser(m2: float = 1.2) -> LaserSource:
    return LaserSource(wl_um=WL, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(m2, m2))


def test_gsm_preview_is_the_embedded_gaussian_and_the_full_tier_keeps_every_mode(monkeypatch):
    """Lead Q1 (A): the resolved GsmPipeline builds the preview with max_modes = 1 (HG00 of w_b, its truncation
    note, is_preview); the full tier is today's all-mode build, bit for bit."""
    from optray.gui.adapters.section_real import build_section
    from optray.sources.gsm_pipeline import GsmPipeline

    made: list[int | None] = []
    real_resolve = session_mod._resolve

    def resolve(key: str):
        obj = real_resolve(key)
        if key != "gsm_pipeline":
            return obj

        def factory(*args, **kwargs):
            made.append(kwargs.get("max_modes"))
            return obj(*args, **kwargs)

        return factory

    monkeypatch.setattr(session_mod, "_resolve", resolve)
    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    s = Session()
    try:
        s.set_grid(grid)
        s.set_system(_thin_lens())
        gen = s.set_source(_gsm_laser())
        _wait_state(s, ("ready",), gen)
        assert sorted(made, key=str) == [1, None]
        prev = s.section_at(150.0, tier="preview")
        assert prev.is_preview and len(s._preview.modes) == 1
        assert any(code == "energy_loss" and "GSM 모드 1개로 절단" in text for code, text in prev.warnings)
        full = s.section_at(150.0)
        assert not full.is_preview and len(s._full.modes) > 1
        assert not any("GSM 모드 1개로 절단" in text for _, text in full.warnings)
        system = s._system_locked()
        today = GsmPipeline(system, s._glass_provider(), _gsm_laser(), grid).build_cache(preview=False)
        ref = build_section(today, 150.0, s.s_range(), gen, "auto")
        assert np.array_equal(full.wave, ref.wave) and np.array_equal(full.ideal, ref.ideal)
        assert full.warnings == ref.warnings
        assert prev.radius_ideal_mm == pytest.approx(full.radius_ideal_mm, rel=0.05)  # nominal-M² ideal, both tiers
    finally:
        s.close()


def test_an_injected_gsm_factory_builds_both_tiers_as_before(w5_sess):
    gsm = w5_sess.gsm_fake
    gen = w5_sess.set_source(_gsm_laser())
    _wait_state(w5_sess, ("ready",), gen)
    assert len(gsm.pipelines) == 1 and gsm.builds == [True, False]  # one pipeline, called without max_modes


# --- v1.12: per-query section tokens and kind-scoped cancel ------------------------------------------------


def _in_flight_section(sess: Session, fake: _FakeFactory, s_mm: float = 30.0):
    """Start a section on a thread that blocks inside the cache's at(); returns (thread, errors, results)."""
    fake.at_gate.clear()
    fake.at_started.clear()
    errors: list[Exception] = []
    results: list = []

    def query() -> None:
        try:
            results.append(sess.section_at(s_mm))
        except Exception as exc:  # noqa: BLE001 - recorded for the assert
            errors.append(exc)

    t = threading.Thread(target=query, daemon=True)
    t.start()
    assert fake.at_started.wait(WAIT_S)
    return t, errors, results


def test_each_section_query_gets_its_own_token(lens_sess, fake):
    fake.query_tokens.clear()
    lens_sess.section_at(11.0)
    lens_sess.section_at(12.0)
    a, b = fake.query_tokens
    assert a is not None and b is not None and a is not b and not a.is_cancelled()


@pytest.mark.parametrize(
    ("call", "cancelled"),
    [("cancel()", True), ("cancel(gen, 'cache')", True), ("cancel(None, 'cache')", True),
     ("cancel(gen)", False), ("cancel(gen, 'led')", False), ("cancel(gen, 'mask')", False),
     ("cancel(gen - 1, 'cache')", False)],
)  # fmt: skip
def test_session_cancel_trips_in_flight_sections_per_the_v1_12_table(lens_sess, fake, call, cancelled):
    """CCR perf-session 1/2: cancel(None) and kind "cache" stop a section of the current cache (a RuntimeError,
    the cache stays served); a background-kind or another generation's cancel leaves it running."""
    gen = lens_sess.generation
    t, errors, results = _in_flight_section(lens_sess, fake)
    eval(f"lens_sess.{call}", {"lens_sess": lens_sess, "gen": gen})  # noqa: S307 - the parametrised call
    if cancelled:
        t.join(WAIT_S)
        assert not t.is_alive() and not results
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError) and "section cancelled" in str(errors[0])
    fake.at_gate.set()
    t.join(WAIT_S)
    assert not t.is_alive()
    if not cancelled:
        assert not errors and results[0].generation == gen
    assert lens_sess.cache_status().state == "ready"
    assert lens_sess.section_at(31.0).generation == gen  # the cache is still served


def test_kind_scoped_cancel_stops_only_that_kind(w5_sess, prog):
    """R3a H1 follow-up: a mask-tab cancel no longer stops the LED feed's job of the same generation."""
    w5_sess.set_source(_led())
    prog.gate.clear()
    mask = Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01)
    led, msk = _Sink(), _Sink()
    gen = w5_sess.start_led_section(10.0, led)
    w5_sess.start_mask_imaging(mask, 150.0, msk)
    w5_sess.cancel(gen, "mask")
    assert msk.done.wait(WAIT_S) and msk.last().cancelled
    assert not led.done.is_set()
    w5_sess.cancel(None, "led")
    assert led.done.wait(WAIT_S) and led.last().cancelled
    led2, msk2 = _Sink(), _Sink()
    w5_sess.start_led_section(10.0, led2)
    w5_sess.start_mask_imaging(mask, 150.0, msk2)
    w5_sess.cancel(gen, "led")
    assert led2.done.wait(WAIT_S) and led2.last().cancelled and not msk2.done.is_set()
    prog.gate.set()
    assert msk2.done.wait(WAIT_S) and not msk2.last().cancelled


def test_cache_kind_cancel_ends_the_build_and_keeps_serving_the_preview(sess, fake):
    """kind="cache": the laser build of that generation ends cancelled; the published preview stays served,
    even for a cache that checks its build token on every query (GsmCache)."""
    sess.set_system(_thin_lens())
    fake.full_gate.clear()
    gen = sess.set_source(_laser())
    _wait_state(sess, ("building_full",), gen)
    sess.cancel(gen, "cache")
    assert _wait_state(sess, ("cancelled", "ready"), gen).state == "cancelled"
    res = sess.section_at(10.0)
    assert res.is_preview and res.generation == gen
    fake.full_gate.set()
    sess.cancel(gen - 1, "cache")  # an older generation: nothing to do
    assert sess.cache_status().state == "cancelled"


def test_cancel_none_also_keeps_a_published_preview_served(sess, fake):
    sess.set_system(_thin_lens())
    fake.full_gate.clear()
    gen = sess.set_source(_laser())
    _wait_state(sess, ("building_full",), gen)
    sess.cancel()
    _wait_state(sess, ("cancelled",), gen)
    assert sess.section_at(10.0).is_preview
    fake.full_gate.set()


# --- perf-cache 3648dec: in-glass entry planes warmed in the background after a tier publishes ---------------


def _warm_events(fake: _FakeFactory) -> list[tuple]:
    return [c for c in fake.calls if c[0] in ("warm", "warmed", "warm_cancelled")]


def _wait_for(pred, what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not pred():
        assert time.monotonic() < deadline, what
        time.sleep(0.002)


WARM_DELAY_TEST_S = 0.02


@pytest.fixture
def warm_fake(fake, monkeypatch):
    fake.warm_gate = threading.Event()
    fake.warm_gate.set()
    monkeypatch.setattr(session_mod, "WARM_DELAY_S", WARM_DELAY_TEST_S)  # keep the tests quick
    return fake


def test_only_the_full_tier_is_warmed_after_ready_without_any_query(sess, warm_fake):
    """The full tier is warmed after ready; the preview never is (its first in-glass hit is 55-120 ms, while a preview
    warm ran into the full build and the next rebuild: rebuild clock x1.2-2.5, perf-session warm A/B)."""
    sess.set_system(_thin_lens())
    warm_fake.calls.clear()
    gen = sess.set_source(_laser())
    _wait_state(sess, ("ready",), gen)
    _wait_for(lambda: ("warmed", False) in warm_fake.calls, "the full tier warmed")
    time.sleep(0.05)
    assert [c for c in _warm_events(warm_fake) if c[0] == "warm"] == [("warm", False)]  # no preview warm
    assert not [c for c in warm_fake.calls if c[0] == "at"]  # nothing was queried


def test_the_warm_waits_its_delay_after_ready_and_a_setter_inside_it_skips_it(sess, warm_fake, monkeypatch):
    """WARM_DELAY_S: a setter right after ready (a slider drag, a source edit) cancels the warm before it starts, so
    a warm never competes with the rebuild that follows it closely."""
    monkeypatch.setattr(session_mod, "WARM_DELAY_S", 30.0)  # far longer than the test: ordering, not timing
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    warm_fake.calls.clear()
    warm_fake.warm_started.clear()
    gen = sess.set_source(_laser(w0=1.5))
    _wait_state(sess, ("ready",), gen)
    assert not warm_fake.warm_started.wait(0.3)  # gen's warm is still in its delay
    monkeypatch.setattr(session_mod, "WARM_DELAY_S", WARM_DELAY_TEST_S)
    sess.set_source(_laser(w0=2.0))  # inside the delay of gen's warm
    _wait_state(sess, ("ready",), sess.generation)
    _wait_for(lambda: ("warmed", False) in warm_fake.calls, "the newest generation warmed")
    assert [c for c in _warm_events(warm_fake) if c[0] == "warm"] == [("warm", False)]  # gen's warm was skipped


def test_warming_never_delays_the_preview_or_ready_and_waits_for_the_full_build(sess, warm_fake):
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    warm_fake.warm_gate.clear()  # every warm blocks
    warm_fake.full_gate.clear()
    warm_fake.calls.clear()
    warm_fake.warm_started.clear()
    seen: list[str] = []
    done = threading.Event()

    def on_status(st: CacheStatus) -> None:
        seen.append(st.state)
        if st.state == "ready":
            done.set()

    gen = sess.rebuild_cache(on_status)
    _wait_state(sess, ("building_full",), gen)
    time.sleep(0.05)  # give a misplaced preview warm the chance to start
    assert not warm_fake.warm_started.is_set()  # no warming while the full tier builds
    warm_fake.full_gate.set()
    assert done.wait(WAIT_S)  # ready is published although every warm blocks
    assert seen == ["building_preview", "preview_ready", "building_full", "ready"]
    assert warm_fake.warm_started.wait(WAIT_S)
    warm_fake.warm_gate.set()


def _blocked_warm_after_ready(s: Session, fake: _FakeFactory) -> int:
    """A ready generation whose full-tier warm is running and blocked on the gate."""
    s.set_system(_thin_lens())
    _wait_state(s, ("ready",), s.generation)
    _wait_for(lambda: ("warmed", False) in fake.calls, "first warm")
    fake.warm_gate.clear()
    fake.warm_started.clear()
    fake.calls.clear()
    gen = s.rebuild_cache()
    _wait_state(s, ("ready",), gen)
    assert fake.warm_started.wait(WAIT_S)
    return gen


@pytest.mark.parametrize("action", ["set_source", "cancel_cache", "cancel_all"])
def test_a_bump_or_a_cache_cancel_stops_the_warming(sess, warm_fake, action):
    gen = _blocked_warm_after_ready(sess, warm_fake)
    if action == "set_source":
        sess.set_source(_laser(w0=2.0))
    elif action == "cancel_cache":
        sess.cancel(gen, "cache")
    else:
        sess.cancel()
    _wait_for(lambda: ("warm_cancelled", False) in warm_fake.calls, "the running warm saw its token")
    warm_fake.warm_gate.set()
    _wait_state(sess, ("ready",), sess.generation)
    assert sess.section_at(10.0).generation == sess.generation  # a cancel leaves the cache itself served


def test_a_background_cancel_of_the_generation_leaves_the_warming_alone(sess, warm_fake):
    gen = _blocked_warm_after_ready(sess, warm_fake)
    sess.cancel(gen)  # LED / mask only
    time.sleep(0.05)
    assert not [c for c in warm_fake.calls if c[0] == "warm_cancelled"]
    warm_fake.warm_gate.set()
    _wait_for(lambda: ("warmed", False) in warm_fake.calls, "the warm finished")


def test_close_returns_promptly_while_warming(warm_fake, caplog):
    """close() during a warm: the warm sees its token, so the scheduler abandons nothing (structural: no
    "abandoning" warning, which it logs when a job ignores the cancel for SHUTDOWN_TIMEOUT_S)."""
    s = Session(pipeline_factory=warm_fake)
    _blocked_warm_after_ready(s, warm_fake)
    with caplog.at_level("WARNING", logger=scheduler_mod.__name__):
        s.close()
    assert not [r for r in caplog.records if "abandoning" in r.getMessage()]
    assert ("warm_cancelled", False) in warm_fake.calls
    warm_fake.warm_gate.set()


def test_a_cache_without_warm_interiors_gets_no_warm_job(lens_sess, fake):
    """GsmCache and plain fakes have no ``warm_interiors``: nothing is submitted for them."""
    assert not [j for j in lens_sess._scheduler._jobs if j.lane == "background"]


def test_the_real_pipeline_cache_has_its_glass_entries_made_after_ready_without_a_query():
    from optray.wave.pipeline import _Interior

    s = Session()
    try:
        s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
        assert s.open_lens(LA1131).ok
        gen = s.set_source(LaserSource(wl_um=0.5876, w0_mm=(1.0, 1.0), waist_s_mm=0.0, m2=(1.0, 1.0)))
        _wait_state(s, ("ready",), gen)
        interiors = [p for p in s._full._pieces if isinstance(p, _Interior)]
        assert interiors and all(p.gaps for p in interiors)
        _wait_for(lambda: all(len(p.entries) == len(p.gaps) for p in interiors), "every glass entry plane made")
        assert not s._sections  # no section was asked for
    finally:
        s.close()


def test_the_warm_is_a_one_thread_helper_job(sess, warm_fake):
    """The warm never takes a user job's threads: it is submitted as a scheduler helper (1 thread, not a peer)."""
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    _wait_for(lambda: ("warmed", False) in warm_fake.calls, "first warm")
    warm_fake.warm_gate.clear()
    warm_fake.warm_started.clear()
    gen = sess.rebuild_cache()
    _wait_state(sess, ("ready",), gen)
    assert warm_fake.warm_started.wait(WAIT_S)
    warm_jobs = [j for j in sess._scheduler._jobs if j.lane == "background" and j.kind == "cache"]
    assert warm_jobs and all(j.helper for j in warm_jobs)
    assert all(sess._scheduler._held.get(j) == 1 for j in warm_jobs)
    warm_fake.warm_gate.set()


def test_a_section_query_runs_within_the_interactive_budget_minus_its_helpers(lens_sess, monkeypatch):
    """R8 (I6 R2 L1): a GSM ``at`` sizes its mode pool by ``wave.fft.fft_threads()``; the session runs the query
    under the interactive budget minus its build_section helper, so pool + helpers stay within 4."""
    from optray.engine.scheduler import LANE_THREAD_BUDGET
    from optray.gui.adapters.section_real import SECTION_HELPER_THREADS
    from optray.wave import fft as wave_fft

    seen: list[int] = []
    real = session_mod.build_section

    def spy(*args, **kwargs):
        seen.append(wave_fft.fft_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(session_mod, "build_section", spy)
    lens_sess.section_at(33.0)
    assert seen == [LANE_THREAD_BUDGET["interactive"] - SECTION_HELPER_THREADS] == [3]
    assert wave_fft.fft_threads() == wave_fft.FFT_THREADS_DEFAULT  # the scope ends with the query


def test_an_led_s_in_front_of_the_led_cache_floor_is_clamped_onto_it_with_s_clamped(prog):
    """I6 R2 M3: s_range() starts at the emitter, but an LED section exists only from led_section's input plane on
    (the first operator; s = 0 for the thin lens at SURF 1). An s in between is clamped onto that floor with the
    s_clamped warning, as the laser path clamps, instead of failing; an s past the floor is passed unchanged."""
    s = Session(led_section_iter=prog.led, image_mask=prog.mask)  # the real wave pipeline gives the floor
    try:
        s.set_system(_thin_lens())
        s.set_source(_led(distance=80.0))
        assert s.s_range()[0] == -80.0
        for s_req, s_used, warned in ((-40.0, 0.0, True), (-80.0, 0.0, True), (25.0, 25.0, False)):
            sink = _Sink()
            s.start_led_section(s_req, sink)
            assert sink.done.wait(WAIT_S)
            assert prog.calls[-1][3] == pytest.approx(s_used, abs=1e-9)
            assert all((("s_clamped", S_CLAMPED_WARNING) in u.warnings) == warned for u in sink.updates)
            assert not sink.last().failed
    finally:
        s.close()


# --- I6 R1 M3: the process-wide FFT-layer caches (wave.fft.clear_caches) ------------------------------------


@pytest.fixture
def clear_hook():
    """A ``wave.fft.on_clear_caches`` hook that records the thread of every clear (removed afterwards)."""
    from optray.wave import fft as wave_fft

    calls: list[str] = []

    def hook() -> None:
        calls.append(threading.current_thread().name)

    wave_fft.on_clear_caches(hook)
    yield calls
    wave_fft._clear_hooks.remove(hook)


def test_close_leaves_the_fft_layer_caches_empty(clear_hook):
    """close() empties the kernel cache and every registered cache (concentric input/scratch, ASM kernels,
    imager bands), so a closed session's planes do not keep hundreds of MB alive."""
    from optray.wave import fft as wave_fft

    s = Session()
    s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
    assert s.open_lens(LA1131).ok
    _wait_state(s, ("ready",), s.generation)
    s.section_at(20.0)
    assert wave_fft.kernel_cache.info().entries > 0
    clear_hook.clear()
    s.close()
    assert clear_hook  # the registered caches were cleared
    assert wave_fft.kernel_cache.info().entries == 0


def test_a_new_system_clears_the_fft_caches_in_its_build_job_and_a_source_change_does_not(fake, clear_hook):
    """A new lens makes the cached kernels useless: its build job clears them first (off the GUI thread, before the
    pipeline is made). A source or grid change keeps them: clearing there cost the rebuild clock (+47 ms preview,
    +0.1 s full on LA1131, W6 measurement), since most kernels are reused."""
    s = Session(pipeline_factory=fake)
    try:
        clear_hook.clear()
        n = len(fake.pipelines)
        gen = s.set_system(_thin_lens())
        _wait_state(s, ("ready",), gen)
        assert len(clear_hook) == 1 and clear_hook[0] != threading.main_thread().name
        assert len(fake.pipelines) == n + 1
        gen = s.set_source(_laser(w0=2.0))
        _wait_state(s, ("ready",), gen)
        s.set_grid(GridSpec(n=128, preview_n=64))
        _wait_state(s, ("ready",), s.generation)
        assert len(clear_hook) == 1  # no clear for a source or grid change
        assert s.open_lens(LA1131).ok
        _wait_state(s, ("ready", "failed"), s.generation)
        assert len(clear_hook) == 2
    finally:
        s.close()


def _hold_interactive(sess, gen):
    """Submit an interactive job (as a cache build is) that runs until the returned event is set."""
    started, release = threading.Event(), threading.Event()

    def build(ctx) -> None:
        started.set()
        release.wait(WAIT_S)

    sess._scheduler.submit("cache", gen, build, lambda u: None, lane="interactive", supersede=False)
    assert started.wait(WAIT_S)
    return release


def test_a_bump_stops_a_running_warm_at_its_next_poll(sess, warm_fake):
    """Drain #3: a bump sets the warm's token, and the running warm (polling it, as an entry under wave.cancel.scope
    does) stops at its very next check, nothing stored."""
    _blocked_warm_after_ready(sess, warm_fake)  # the warm polls its token in a loop (warm_gate closed)
    _wait_for(lambda: len([c for c in warm_fake.calls if c[0] == "warm_poll"]) > 2, "the warm polls")
    sess.set_source(_laser(w0=2.0))
    _wait_for(lambda: ("warm_cancelled", False) in warm_fake.calls, "the warm stopped")
    tail = warm_fake.calls[warm_fake.calls.index(("warm_cancelled", False)) :]
    assert [c for c in tail if c[0] == "warm_poll"] == []
    warm_fake.warm_gate.set()


def test_the_warm_starts_nothing_while_an_interactive_job_runs_and_resumes_after_it(sess, warm_fake):
    """Drain #3 decision (2): an interactive job (a build) queued or running makes the warm's next check stop it;
    the warm starts again only once the job is over (event order, no wall clock)."""
    gen = _blocked_warm_after_ready(sess, warm_fake)
    _wait_for(lambda: len([c for c in warm_fake.calls if c[0] == "warm_poll"]) > 2, "the warm polls")
    release = _hold_interactive(sess, gen)
    _wait_for(lambda: ("warm_cancelled", False) in warm_fake.calls, "the build preempted the warm")
    warm_fake.calls.append(("released",))
    release.set()
    _wait_for(lambda: warm_fake.calls[-1] == ("warm_poll",), "the warm resumed")
    i_released = warm_fake.calls.index(("released",))
    i_cancel = warm_fake.calls.index(("warm_cancelled", False))
    assert [c for c in warm_fake.calls[i_cancel + 1 : i_released] if c[0] in ("warm", "warm_poll")] == []
    assert ("warm", False) in warm_fake.calls[i_released:]  # warmed again after the build
    warm_fake.warm_gate.set()


def test_a_preempted_warm_never_holds_the_gap_lock_a_section_query_needs(sess, warm_fake):
    """Lead condition: the warm never waits inside an entry. While a build runs, a query of the gap the warm was
    making gets its lock (with the earlier pausing token it would wait for the whole build)."""
    gen = _blocked_warm_after_ready(sess, warm_fake)
    _wait_for(lambda: len([c for c in warm_fake.calls if c[0] == "warm_poll"]) > 2, "the warm holds the gap")
    release = _hold_interactive(sess, gen)
    got = threading.Event()

    def query() -> None:  # a section of that gap: it needs the entry's gate
        with warm_fake.gap_lock:
            got.set()

    threading.Thread(target=query, daemon=True).start()
    try:
        assert got.wait(WAIT_S)  # hang guard: the warm let go of the gap while the build still runs
        assert not release.is_set()
    finally:
        release.set()
    warm_fake.warm_gate.set()


def test_every_led_update_carries_the_s_the_job_computes_and_mask_updates_none(prog):
    """v1.13 ProgressUpdate.s_mm (I6 re-verify N1): every LED update (reports, heartbeats, the terminal) carries the s
    the job computes after the session's clamps: the LED cache floor for an s in front of it (with s_clamped), the
    requested s inside the range; a mask job's updates carry None."""
    s = Session(led_section_iter=prog.led, image_mask=prog.mask)  # the real wave pipeline gives the floor
    try:
        s.set_system(_thin_lens())
        s.set_source(_led(distance=80.0))
        for s_req, s_used in ((-40.0, 0.0), (25.0, 25.0)):
            prog.gate.clear()  # hold the job past its preview: heartbeats follow
            sink = _Sink()
            s.start_led_section(s_req, sink)
            _wait_for(lambda sink=sink: sum(u.image is None and not u.done for u in sink.updates) >= 3, "heartbeats")
            prog.gate.set()
            assert sink.done.wait(WAIT_S)
            got = [u.s_mm for u in sink.updates]
            assert all(v is not None and v == pytest.approx(s_used, abs=1e-9) for v in got), set(got)
            assert sink.last().done and not sink.last().failed
        sink = _Sink()
        s.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, sink)
        assert sink.done.wait(WAIT_S)
        assert {u.s_mm for u in sink.updates} == {None}
    finally:
        s.close()


# --- W7: the z range end (v1.14 set_s_end; user decision 2026-10-24), app review L1 / L4 ---------------------


def _carbide() -> LaserSource:
    from optray.sources.presets import get_preset

    return get_preset("CARBIDE CB3-120W").source


def test_la1131_carbide_output_waist_lies_in_the_range_and_its_section_is_not_clamped():
    """User decision: by default the range reaches the focus. LA1131 + the CARBIDE preset (M² 1.2, a GSM cache): the
    output waist (~52.6 mm, past the image surface at 49.5 mm) lies inside s_range, and the section there is a wave
    field of the cache (GsmPipeline forwards s_end_mm to its base, which appends a free segment; lead decision b'),
    without s_clamped."""
    s = Session()
    try:
        s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
        assert s.open_lens(LA1131).ok
        gen = s.set_source(_carbide())
        _wait_state(s, ("ready",), gen)
        waist, z_r = session_mod.laser_output_waist(s.system, s._glass_provider(), _carbide())
        assert 50.0 < waist < 55.0 and z_r > 0.0
        lo, hi = s.s_range()
        vs = vertex_s_mm(s.system)
        assert hi > waist > vs[-1] and hi == pytest.approx(session_mod.auto_s_end(s.system, s._glass_provider(),
                                                                                   _carbide()))  # fmt: skip
        res = s.section_at(waist)
        assert res.s_mm == pytest.approx(waist) and not any(code == "s_clamped" for code, _ in res.warnings)
    finally:
        s.close()


def test_set_s_end_moves_the_end_none_restores_it_and_open_lens_resets_it(sess):
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    lo, auto = sess.s_range()
    gen = sess.generation
    assert sess.set_s_end(400.0) == gen + 1  # bumps (the cache is rebuilt over the new range)
    assert sess.s_range() == (lo, 400.0)
    sess.set_s_end(None)
    assert sess.s_range() == (lo, auto)
    sess.set_s_end(300.0)
    sess.set_system(_thin_lens())  # a new system restores the automatic end
    assert sess.s_range()[1] == pytest.approx(auto)
    sess.set_s_end(300.0)
    assert sess.open_lens(LA1131).ok
    assert sess.s_range()[1] != 300.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -200.0, -11.0])
def test_set_s_end_rejects_a_non_finite_end_or_one_before_the_start(sess, bad):
    sess.set_system(_thin_lens())
    sess.set_source(_laser(waist=-10.0))  # range start -10
    gen = sess.generation
    with pytest.raises(ValueError):
        sess.set_s_end(bad)
    assert sess.generation == gen


def test_the_automatic_end_reaches_the_image_for_every_source_kind(sess):
    """laser: its output waist + margin; LED / point source: the paraxial image of the object; plane wave: the back
    focal point. The thin f = 100 mm lens at s = 0 with its image surface at 200 mm."""
    sess.set_system(_thin_lens())
    for source, s_img in (
        (PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=150.0, na=0.02), 300.0),  # 1/150 + 1/300 = 1/100
        (PlaneWaveSource(WL, 5.0), 100.0),
    ):
        sess.set_source(source)
        assert sess.s_range()[1] == pytest.approx(max(200.0, s_img + 25.0))  # margin 0.25 |EFL|
    sess.set_source(_laser(waist=-100.0))  # a waist at the front focal point: output waist at the back focal point
    waist, z_r = session_mod.laser_output_waist(sess.system, sess._glass_provider(), _laser(waist=-100.0))
    assert waist == pytest.approx(100.0)
    assert sess.s_range()[1] == pytest.approx(max(200.0, waist + max(25.0, 3.0 * z_r, 5.0)))


def test_a_lens_with_an_infinite_image_gap_gets_a_finite_range(sess):
    """W7 core M1: ball lenses (67-380..396) have an infinite image gap, so start_s gives -inf behind an object at
    infinity and the last vertex is infinite: the session range stays finite."""
    ball = build_system(
        (
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 20.0, math.inf, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ),
        wavelengths_um=(WL,),
        enpd_mm=4.0,
    )
    sess.set_system(ball)
    for source in (PlaneWaveSource(WL, 4.0), _laser(), PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=50.0,
                                                                          na=0.02)):  # fmt: skip
        sess.set_source(source)
        lo, hi = sess.s_range()
        assert math.isfinite(lo) and math.isfinite(hi) and lo < 0.0 < hi, (source, lo, hi)


def test_a_stale_publish_returns_false_so_a_racing_build_stops(lens_sess):
    """App review L1: a build of an overtaken generation stores nothing, and _publish tells it to stop."""
    old = lens_sess.generation
    lens_sess.rebuild_cache()
    ref = session_mod.weakref.ref(lens_sess)
    assert session_mod._publish(ref, CacheStatus(old, "preview_ready", "late"), None) is False


def test_a_setter_racing_the_submit_cancels_the_build_it_overtook(sess, fake, monkeypatch):
    """App review L1: thread B bumps the generation after thread A's submit check but before its submit: A's job
    is cancelled right after the submit instead of building both tiers for a stale generation."""
    sess.set_system(_thin_lens())
    _wait_state(sess, ("ready",), sess.generation)
    real_submit = sess._scheduler.submit
    jobs = []

    def submit(kind, generation, *a, **kw):
        job = real_submit(kind, generation, *a, **kw)
        jobs.append(job)
        if kind == "cache" and not kw.get("helper"):
            with sess._cond:
                sess._bump_locked()  # B's setter lands here, with nothing of its own to submit
        return job

    monkeypatch.setattr(sess._scheduler, "submit", submit)
    fake.preview_gate.clear()
    sess.set_source(_laser(w0=2.0))
    builds = [j for j in jobs if j.kind == "cache" and not j.helper]
    assert builds and builds[0].cancelled
    fake.preview_gate.set()


def test_starts_after_close_deliver_one_cancelled_terminal(w5_sess):
    """App review L4: after close(), start_led_section / start_mask_imaging do not raise; like a stale start they
    return the generation and deliver one cancelled terminal update ("session closed")."""
    w5_sess.set_source(_led())
    w5_sess.close()
    for start in (
        lambda sink: w5_sess.start_led_section(10.0, sink),
        lambda sink: w5_sess.start_mask_imaging(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01), 150.0, sink),
    ):
        sink = _Sink()
        assert start(sink) == w5_sess.generation
        assert len(sink.updates) == 1 and sink.last().done and sink.last().cancelled
        assert "session closed" in sink.last().message


def test_laser_envelope_through_an_infinite_image_gap_is_finite(monkeypatch):
    """perf-fft's ball-lens fix emits the last gap as T = [[1, ±inf], [0, 1]] with the image surface at s = inf:
    the infinite gap keeps the medium's rate (1/|n|, as a finite gap gives) and the element at s = inf is not
    applied, so the envelope stays finite (red before: inf/inf -> NaN)."""
    ball = build_system(
        (
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 20.0, math.inf, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ),
        wavelengths_um=(WL,),
        enpd_mm=4.0,
    )
    lens = np.array([[1.0, 0.0], [-1.0 / 20.0, 1.0]])

    def element_matrices(system, wl_um, glass, axis):
        return [
            ("S1", lens, 0.0),
            ("gap1-2", np.array([[1.0, math.inf], [0.0, 1.0]]), 0.0),
            ("S2", np.eye(2), math.inf),
        ]

    monkeypatch.setattr(session_mod, "element_matrices", element_matrices)
    s = np.array([-10.0, 0.0, 5.0, 20.0, 1000.0])
    wx, wy = session_mod.laser_envelope(ball, default_glass_provider(), _laser(waist=-10.0), s)
    assert np.all(np.isfinite(wx)) and np.all(np.isfinite(wy)) and np.all(wx > 0.0)
    assert wx[3] < wx[1]  # focusing toward f = 20 mm


def test_a_laser_lit_mask_uses_the_session_object_distance():
    """W7 gui-mask: the GUI's laser object-distance control calls set_object_distance; the mask job gets the
    session's system copy (SURF 0 DISZ = that distance, D12), so on LA1131 (object at infinity in the ZMX) the mask
    plane is at -200 mm and the job runs instead of failing with "object plane is at infinity"."""
    s = Session()
    try:
        s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
        assert s.open_lens(LA1131).ok
        s.set_object_distance(200.0)
        assert isinstance(s.source, LaserSource)
        image_s = s.paraxial().image_s_mm
        assert math.isfinite(image_s)
        sink = _Sink()
        s.start_mask_imaging(Mask(t=np.ones((32, 32)), dx_mm=0.05, dy_mm=0.05), image_s, sink, n_points=1)
        assert sink.done.wait(60.0)
        last = sink.last()
        assert not last.failed, last.message
        assert not last.cancelled and last.image is not None
    finally:
        s.close()


def test_each_build_gets_the_session_end_when_its_factory_takes_s_end_mm(fake):
    """v1.14 + lead decision b': the laser build gets the session's z-range end as ``s_end_mm`` (WavePipeline appends
    a free segment to it); set_s_end rebuilds with the new end; a factory without the keyword is called as before."""
    ends: list[float | None] = []

    def factory(system, glass, source, grid, surface_model="ray", *, s_end_mm=None):
        ends.append(s_end_mm)
        return fake(system, glass, source, grid, surface_model)

    s = Session(pipeline_factory=factory)
    try:
        s.set_system(_thin_lens())
        gen = s.set_source(_laser())
        _wait_state(s, ("ready",), gen)
        assert ends[-1] == s.s_range()[1]
        gen = s.set_s_end(400.0)
        _wait_state(s, ("ready",), gen)
        assert ends[-1] == 400.0
    finally:
        s.close()
    plain = Session(pipeline_factory=fake)  # the fake has no s_end_mm: no keyword, as before
    try:
        plain.set_system(_thin_lens())
        _wait_state(plain, ("ready",), plain.set_source(_laser()))
    finally:
        plain.close()


def _ac11_laser() -> LaserSource:
    return LaserSource(wl_um=0.6328, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(1.0, 1.0))


def test_a_laser_section_past_the_image_surface_is_a_cache_plane_up_to_the_session_end():
    """Lead decision b': the build gets the session end, the cache appends a free segment from the image-surface
    label to it, so LA1131's output waist (past the image surface at 49.5 mm) is served unclamped."""
    s = Session()
    try:
        s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
        assert s.open_lens(LA1131).ok
        gen = s.set_source(_ac11_laser())
        _wait_state(s, ("ready",), gen)
        waist, _ = session_mod.laser_output_waist(s.system, s._glass_provider(), _ac11_laser())
        assert waist > vertex_s_mm(s.system)[-1]
        assert s._full.s_range()[1] == pytest.approx(s.s_range()[1])  # the cache reaches the session end
        res = s.section_at(waist)
        assert res.s_mm == pytest.approx(waist) and not any(code == "s_clamped" for code, _ in res.warnings)
    finally:
        s.close()


def test_the_appended_segment_equals_a_build_with_the_image_surface_moved_to_the_end():
    """Accuracy of the extension (AC-11 style): past the image label the session's sections equal, bit for bit, those
    of the same lens whose image surface is moved to the session end (perf-cache: the appended segment starts on
    the last surface and is planned over its whole span, like a moved image gap)."""
    a, b = Session(), Session()
    try:
        for s in (a, b):
            s.set_grid(GridSpec(n=64, preview_n=32, auto_promote=False))
        assert a.open_lens(LA1131).ok
        _wait_state(a, ("ready",), a.set_source(_ac11_laser()))
        end = a.s_range()[1]
        image = vertex_s_mm(a.system)[-1]
        surfs = list(a.system.surfaces)
        surfs[-2] = replace(surfs[-2], thickness=surfs[-2].thickness + (end - image))
        b.set_system(replace(a.system, surfaces=tuple(surfs)))
        b.set_s_end(end)
        _wait_state(b, ("ready",), b.set_source(_ac11_laser()))
        for z in (image + 0.5 * (end - image), image + 0.9 * (end - image)):
            ra, rb = a.section_at(z), b.section_at(z)
            assert np.array_equal(ra.wave, rb.wave) and ra.dx_mm == rb.dx_mm, z
            assert ra.radius_wave_mm == rb.radius_wave_mm
    finally:
        a.close()
        b.close()


# --- W7 round 2 R2-2: an LED or point source always has a finite positive distance ------------------------


@pytest.mark.parametrize("bad", [math.inf, -math.inf, 0.0, -5.0])
@pytest.mark.parametrize("kind", ["led", "point"])
def test_an_led_or_point_source_rejects_a_non_finite_or_non_positive_object_distance(sess, kind, bad):
    """R2-2: set_object_distance(inf) with an LED or point source used to install it at infinity (side_view then
    raised). The emitter / object plane must lie a finite positive distance before V1: ValueError, no bump, nothing
    changed; the side view still draws."""
    sess.set_system(_thin_lens())
    source = _led(80.0) if kind == "led" else PointSource(wl_um=WL, xy_mm=(0.0, 0.0), distance_mm=80.0, na=0.02)
    sess.set_source(source)
    gen = sess.generation
    with pytest.raises(ValueError, match="finite"):
        sess.set_object_distance(bad)
    assert sess.generation == gen and sess.source == source and sess.source.distance_mm == 80.0
    sess.side_view()
    with pytest.raises(ValueError, match="finite"):
        sess.set_source(replace(source, distance_mm=bad))
    assert sess.generation == gen and sess.source == source


def test_a_laser_still_takes_an_infinite_object_distance_and_an_led_then_brings_its_own(sess):
    """The laser's object distance only drives paraxial(), so infinity stays valid there; switching to an LED then
    takes the LED's own finite distance (D12), and the side view draws in both states."""
    sess.set_system(_thin_lens())
    sess.set_source(_laser())
    sess.set_object_distance(math.inf)
    sess.side_view()
    sess.set_source(_led(60.0))
    assert sess.source.distance_mm == 60.0 and sess.paraxial().object_distance_mm == 60.0
    sess.side_view()


def test_an_led_job_gets_the_session_end_when_its_iterator_takes_s_end_mm(prog):
    """r2-m1 (lead decision b' for LED): for a plane past the image surface the LED point-source pipelines reach the
    session end; the session passes it as ``s_end_mm`` to an iterator that takes the keyword by name, and set_s_end
    changes it. A plane inside the old range (up to the image surface) gets no ``s_end_mm``: bitwise the same result
    without the extension, which only cost the first preview (drain #8: AC-19 LED 165 -> 231 ms). An iterator without
    the keyword (the C5 fake) is called as before."""
    calls: list = []

    def led_iter(system, glass, led, s_mm, grid, patches=LED_PATCHES_DEFAULT, *, cancel=None, s_end_mm=None):
        calls.append((s_mm, s_end_mm))
        return prog.led(system, glass, led, s_mm, grid, patches, cancel=cancel)

    s = Session(led_section_iter=led_iter)
    try:
        s.set_system(_thin_lens())  # image surface at s = 200
        s.set_source(_led(80.0))
        for s_end, s_req, expect in ((400.0, 300.0, 400.0), (450.0, 300.0, 450.0), (450.0, 200.0, None),
                                     (450.0, 10.0, None)):  # fmt: skip
            s.set_s_end(s_end)
            sink = _Sink()
            s.start_led_section(s_req, sink)
            assert sink.done.wait(WAIT_S)
            assert calls[-1] == (s_req, expect), calls[-1]
    finally:
        s.close()


def _small_led(distance: float = 80.0) -> LedSource:
    return LedSource(
        emitter_mm=(0.05, 0.05),
        spectrum=Spectrum(center_um=0.53, fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=distance,
    )


def _led_preview(s: Session, z: float) -> tuple[np.ndarray, ProgressUpdate]:
    """The first (preview) image of an LED job at ``z``; the job is cancelled after it (keeps the test quick)."""
    sink = _Sink()
    gen = s.start_led_section(z, sink)
    _wait_for(lambda: any(u.image is not None or u.done for u in sink.updates), "the LED preview")
    first = next(u for u in sink.updates if u.image is not None or u.done)
    s.cancel(gen, "led")
    assert first.image is not None and first.is_preview and not first.failed, first.message
    return np.asarray(first.image), first


def test_an_led_section_in_the_old_range_is_unchanged_by_the_session_end():
    """r2-m1: with the session end passed to the LED point pipelines (s_end_mm), a section inside the old range (before
    the image surface) equals the plain iterator's (s_end_mm None), bit for bit (the preview tier; real pipelines)."""
    from optray.sources.led_section import led_section_iter

    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    s = Session()
    try:
        assert s.open_lens(LA1131).ok
        s.set_grid(grid)
        s.set_source(_small_led(80.0))
        image = vertex_s_mm(s.system)[-1]
        s.set_s_end(image + 20.0)
        z_old = image - 5.0
        img_old, upd_old = _led_preview(s, z_old)
        assert upd_old.s_mm == z_old
        it = led_section_iter(s._system_locked(), s._glass_provider(), _small_led(80.0), z_old, grid)
        plain = next(it)  # the preview accumulator (one patch, the centre wavelength, preview grid)
        it.close()
        assert plain.is_preview and np.array_equal(img_old, np.asarray(plain.image()))
    finally:
        s.close()


def test_an_led_section_past_the_image_surface_equals_a_moved_image_surface():
    """r2-m1 (lead decision b' for LED): with the session end passed to the LED point pipelines, an LED section past
    LA1131's image surface equals, bit for bit, the same lens with its image surface moved to that end (preview tier,
    real pipelines). The end is 80.0 mm: an end that rounds like thickness + delta, so the appended segment and the
    moved image gap sum their path in the same order (other ends differ by float summation only, ~1e-13 relative)."""
    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    a, b = Session(), Session()
    try:
        assert a.open_lens(LA1131).ok
        for s in (a, b):
            s.set_grid(grid)
        a.set_source(_small_led(80.0))
        image = vertex_s_mm(a.system)[-1]
        end = 80.0
        a.set_s_end(end)
        surfs = list(a.system.surfaces)
        surfs[-2] = replace(surfs[-2], thickness=surfs[-2].thickness + (end - image))
        b.set_system(replace(a.system, surfaces=tuple(surfs)))
        b.set_source(_small_led(80.0))
        b.set_s_end(end)
        for z in (image + 0.5 * (end - image), image + 0.9 * (end - image)):
            img_a, upd_a = _led_preview(a, z)
            img_b, upd_b = _led_preview(b, z)
            assert upd_a.s_mm == upd_b.s_mm == z
            assert (upd_a.dx_mm, upd_a.dy_mm) == (upd_b.dx_mm, upd_b.dy_mm), z
            assert np.array_equal(img_a, img_b), z
    finally:
        a.close()
        b.close()
