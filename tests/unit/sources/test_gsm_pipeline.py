"""GsmPipeline against an in-test analytic pipeline (ASM free space + one thin lens) that implements the v1.9
C1/C2 Protocols; the real ``wave_pipeline`` is exercised in the AC runs once P1/P2 merge."""

import math
from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import MAX_REALTIME_MODES, LaserSource
from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    FieldCache,
    GridSpec,
    InputPlane,
    PilotState,
    ReplayableFieldCache,
)
from optray.sources.gsm_pipeline import GsmPipeline
from optray.wave.metrics import second_moment_radius

WL_UM = 0.633
WL = WL_UM * 1e-3
N = 512


class _FakeCache:
    """Analytic cache: input plane at s_in, thin lens (f, at s_lens; inf = free space), ASM propagation."""

    is_preview = False

    def __init__(self, plane: InputPlane, field: Field, pilot: PilotState, f_mm: float, s_lens: float) -> None:
        self.plane, self.field, self.pilot, self.f, self.s_lens = plane, field, pilot, f_mm, s_lens
        self.replays = 0

    def _asm(self, f: Field, ds: float) -> Field:
        ny, nx = f.u.shape
        fx = np.fft.fftfreq(nx, f.dx)[None, :]
        fy = np.fft.fftfreq(ny, f.dy)[:, None]
        kz = 2 * math.pi * np.sqrt(np.maximum(1.0 / WL**2 - fx**2 - fy**2, 0.0))
        u = np.fft.ifft2(np.fft.fft2(f.u) * np.exp(-1j * kz * ds))
        return replace(f, u=u.astype(FIELD_DTYPE), s_mm=f.s_mm + ds)

    def _run(self, f: Field, s: float) -> Field:
        if not math.isfinite(self.f) or s < self.s_lens:
            return self._asm(f, s - f.s_mm)
        f = self._asm(f, self.s_lens - f.s_mm)
        ny, nx = f.u.shape
        x = (np.arange(nx) - nx // 2)[None, :] * f.dx
        y = (np.arange(ny) - ny // 2)[:, None] * f.dy
        lens = np.exp(0.5j * 2 * math.pi / WL * (x * x + y * y) / self.f)
        return self._asm(replace(f, u=(f.u * lens).astype(FIELD_DTYPE)), s - self.s_lens)

    def at(self, s_mm: float) -> Field:
        return self._run(self.field, s_mm)

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        self.replays += 1
        return self._run(field_in, out_s_mm)

    def replay_warnings(self) -> list:
        return []

    def warnings_at(self, s_mm: float) -> list:
        return []

    def medium_mask(self, s_mm: float):
        return np.zeros(self.field.u.shape, dtype=bool)

    def ideal_at(self, s_mm: float):
        """Pilot ABCD intensity, power-normalised to the input."""
        q = self.pilot.Q[0, 0]
        s = s_mm
        if math.isfinite(self.f) and s >= self.s_lens:
            q = q + (self.s_lens - self.plane.s_mm)
            q = 1.0 / (1.0 / q - 1.0 / self.f) + (s - self.s_lens)
        else:
            q = q + (s - self.plane.s_mm)
        ny, nx = self.field.u.shape
        x = (np.arange(nx) - nx // 2)[None, :] * self.field.dx
        y = (np.arange(ny) - ny // 2)[:, None] * self.field.dy
        i = np.exp(2 * math.pi / WL * (1.0 / q).imag * (x * x + y * y))
        p_in = np.sum(np.abs(self.field.u) ** 2) * self.field.dx * self.field.dy
        return i * (p_in / (i.sum() * self.field.dx * self.field.dy))

    def s_range(self) -> tuple[float, float]:
        return (self.plane.s_mm, 1e4)


class _FakePipeline:
    def __init__(self, laser: LaserSource, window_mm: float, f_mm: float, s_lens: float, input_field) -> None:
        self.laser, self.window, self.f, self.s_lens, self.input_field = laser, window_mm, f_mm, s_lens, input_field

    def input_plane(self, preview: bool = False) -> InputPlane:
        d = self.window / N
        return InputPlane(self.laser.waist_s_mm, IDENTITY_FRAME, 1.0, d, d, (N, N))

    def build_cache(self, cancel=None, preview=False) -> _FakeCache:
        field, pilot = self.input_field
        return _FakeCache(self.input_plane(), field, pilot, self.f, self.s_lens)


class _Recorder:
    """Factory that records the constructed pipelines."""

    def __init__(self, window_mm: float, f_mm: float = math.inf, s_lens: float = 0.0) -> None:
        self.window, self.f, self.s_lens = window_mm, f_mm, s_lens
        self.sources: list[LaserSource] = []

    def __call__(self, system, glass, source, grid, surface_model="ray", *, input_field=None):
        self.sources.append(source)
        return _FakePipeline(source, self.window, self.f, self.s_lens, input_field)


def _laser(m2=(1.2, 1.2), w0=0.1, waist=-60.0):
    return LaserSource(wl_um=WL_UM, w0_mm=(w0, w0), waist_s_mm=waist, m2=m2)


def _build(laser, rec, **kw):
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=rec, **kw)  # type: ignore[arg-type]
    return pipe, pipe.build_cache()


def _power(f: Field) -> float:
    return float(np.sum(np.abs(f.u) ** 2, dtype=np.float64)) * f.dx * f.dy


def test_m2_one_delegates_to_the_base_pipeline():
    rec = _Recorder(2.0)
    laser = _laser(m2=(1.0, 1.0))
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=rec)  # type: ignore[arg-type]

    class _Marker:
        def build_cache(self, cancel=None, preview=False):
            return "base-cache"

    marked = lambda *a, **k: _Marker()  # noqa: E731
    pipe._factory = marked
    assert pipe.build_cache() == "base-cache"
    assert rec.sources == []


def test_rejects_non_laser_and_input_field():
    with pytest.raises(ValueError):
        GsmPipeline(object(), object(), object(), GridSpec())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GsmPipeline(object(), object(), _laser(), GridSpec(), input_field=(None, None))  # type: ignore[arg-type]


def test_cache_satisfies_the_protocols():
    _, cache = _build(_laser(), _Recorder(2.0))
    assert isinstance(cache, FieldCache)
    assert isinstance(cache.base, ReplayableFieldCache)


def test_free_space_width_matches_m2_embedded_beam_at_3zr():
    laser = _laser(m2=(1.2, 1.2), w0=0.3, waist=0.0)
    zr = math.pi * 0.3**2 / (1.2 * WL)
    z = 3.0 * zr
    w_exp = 0.3 * math.sqrt(1.0 + (1.2 * WL * z / (math.pi * 0.3**2)) ** 2)
    _, cache = _build(laser, _Recorder(16.0))
    field = cache.at(z)
    wx, wy = second_moment_radius(field)
    assert wx == pytest.approx(w_exp, rel=0.02)
    assert wy == pytest.approx(w_exp, rel=0.02)
    assert field.representation == "plane"


def test_power_is_conserved_by_the_incoherent_sum():
    laser = _laser(m2=(1.2, 1.2), w0=0.3, waist=0.0)
    rec = _Recorder(16.0)
    _, cache = _build(laser, rec)
    p0 = _power(cache.base.field)
    for s in (0.0, 500.0, 3000.0):
        assert _power(cache.at(s)) == pytest.approx(p0, rel=0.01)


def test_focus_radius_matches_m2_embedded_abcd():
    f, d = 49.8, 60.0
    w0, m2 = 0.1, 1.2
    laser = _laser(m2=(m2, m2), w0=w0, waist=-d)
    rec = _Recorder(2.0, f_mm=f, s_lens=0.0)
    _, cache = _build(laser, rec)
    # embedded ABCD: Gaussian of wavelength M²·λ, waist at the input plane, thin lens at s = 0
    q = 1j * math.pi * w0**2 / (m2 * WL) + d
    q_lens = 1.0 / (1.0 / q - 1.0 / f)
    zs = np.linspace(0.0, 120.0, 241)

    def w_abcd(z: float) -> float:
        inv_q = 1.0 / (q_lens + z)
        return math.sqrt(-m2 * WL / (math.pi * inv_q.imag))

    z_f = float(zs[np.argmin([w_abcd(z) for z in zs])])
    wx, wy = second_moment_radius(cache.at(z_f))
    assert wx == pytest.approx(w_abcd(z_f), rel=0.03)
    assert wy == pytest.approx(w_abcd(z_f), rel=0.03)
    # the incoherent sum is wider at focus than the single fundamental of the same beam
    w_single = second_moment_radius(cache.base.at(z_f))[0]
    assert wx > 1.05 * w_single


def test_anisotropic_m2_builds_3x1_modes_and_uses_replay():
    rec = _Recorder(16.0)
    _, cache = _build(_laser(m2=(1.2, 1.0), w0=0.3, waist=0.0), rec)
    assert [(m.m, m.n) for m in cache.modes] == [(0, 0), (1, 0), (2, 0)]
    cache.at(10.0)
    assert cache.base.replays == 2  # mode 0 comes from the base build, modes 1-2 through replay
    wx, wy = second_moment_radius(cache.at(10.0))
    assert wx > wy  # x carries M² = 1.2, y is single mode


def test_pipeline_gets_basis_pilot_and_embedded_window_source():
    laser = _laser(m2=(1.2, 1.2), w0=0.3, waist=0.0)
    rec = _Recorder(16.0)
    pipe, cache = _build(laser, rec)
    assert all(s.m2 == (1.0, 1.0) for s in rec.sources)
    assert rec.sources[-1].w0_mm[0] == pytest.approx(0.3 * math.sqrt(1.2))
    pilot = cache.base.pilot
    assert pilot.zR_mm[0] == pytest.approx(math.pi * (0.3**2 / 1.2) / WL, rel=1e-9)
    assert cache.base.field.representation == "plane"
    assert pipe.source is laser


def test_ideal_is_m2_stretched_pilot_with_same_power():
    laser = _laser(m2=(1.5, 1.5), w0=0.3, waist=0.0)
    _, cache = _build(laser, _Recorder(16.0))
    pilot_i = cache.base.ideal_at(0.0)
    ideal = cache.ideal_at(0.0)
    assert ideal.sum() == pytest.approx(pilot_i.sum(), rel=1e-9)
    f = cache.at(0.0)
    fake = replace(f, u=np.sqrt(ideal).astype(FIELD_DTYPE))
    w_ideal = second_moment_radius(fake)[0]
    w_pilot = second_moment_radius(replace(f, u=np.sqrt(pilot_i).astype(FIELD_DTYPE)))[0]
    assert w_ideal / w_pilot == pytest.approx(math.sqrt(1.5), rel=0.01)


def test_preview_caps_the_mode_count_and_cancel_is_honoured():
    laser = _laser(m2=(3.0, 3.0), w0=0.3, waist=0.0)
    rec = _Recorder(16.0)
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=rec)  # type: ignore[arg-type]
    assert len(pipe.build_cache(preview=True).modes) <= MAX_REALTIME_MODES
    assert len(pipe.build_cache(preview=False).modes) > MAX_REALTIME_MODES

    class _Cancelled:
        def is_cancelled(self) -> bool:
            return True

    with pytest.raises(CancelledError):
        pipe.build_cache(cancel=_Cancelled())  # type: ignore[arg-type]


# --- real wave_pipeline, C1 part (mode 0 through input_field); replay needs P2 ---------------------------

REAL_GRID = GridSpec(n=128, preview_n=64, n_max=512)


@pytest.fixture(scope="module")
def la1131():
    from pathlib import Path

    from optray.zmx.load import load_zmx  # noqa: PLC0415

    result = load_zmx(Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx")
    assert result.ok, result.message
    return result.system


@pytest.fixture(scope="module")
def glass():
    from optray.glass.catalog import default_glass_provider  # noqa: PLC0415

    return default_glass_provider()


def test_real_input_plane_does_not_depend_on_input_field(la1131, glass):
    from optray.wave.pipeline import WavePipeline  # noqa: PLC0415

    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (1.0, 1.0))
    plain = WavePipeline(la1131, glass, laser, REAL_GRID).input_plane()
    pipe_in = GsmPipeline(la1131, glass, replace(laser, m2=(1.2, 1.2)), REAL_GRID)
    cache = pipe_in.build_cache()
    fld = cache.base.at(plain.s_mm)  # the mode-0 build accepted the field on this plane
    wide = WavePipeline(la1131, glass, replace(laser, w0_mm=(1.0 * math.sqrt(1.2),) * 2), REAL_GRID)
    with_field = WavePipeline(
        la1131,
        glass,
        replace(laser, w0_mm=(1.0 * math.sqrt(1.2),) * 2),
        REAL_GRID,
        input_field=(cache.field0, cache.pilot0),
    )
    assert with_field.input_plane() == wide.input_plane()
    assert fld.u.shape == wide.input_plane().shape


def test_real_mode0_is_the_basis_beam_with_input_power(la1131, glass):
    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (1.2, 1.2))
    cache = GsmPipeline(la1131, glass, laser, REAL_GRID).build_cache()
    f_in = cache.field0
    p_in = _power(f_in)
    assert second_moment_radius(f_in)[0] == pytest.approx(1.0 / math.sqrt(1.2), rel=0.02)
    for s in (-5.0, 30.0):
        assert _power(cache.base.at(s)) == pytest.approx(p_in, rel=0.02)


def test_real_sum_focus_radius_matches_m2_embedded_abcd_and_conserves_power(la1131, glass):
    """LA1131, w = 1 mm, M² = 1.2: the replayed mode sum against the M²-embedded pilot Gaussian (ideal_at)."""
    from optray.geometry.frames import vertex_s_mm  # noqa: PLC0415

    m2 = 1.2
    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (m2, m2))
    cache = GsmPipeline(la1131, glass, laser, GridSpec(n=256, preview_n=128, n_max=512)).build_cache()
    p_in = _power(cache.field0)
    s = vertex_s_mm(la1131)[-1] - 0.01  # last s of the build, ~2.5 mm before the paraxial focus
    for s_q in (s - 4.0, s):
        f = cache.at(s_q)
        w_sum = second_moment_radius(f)[0]
        w_ideal = second_moment_radius(replace(f, u=np.sqrt(cache.ideal_at(s_q)).astype(FIELD_DTYPE)))[0]
        assert w_sum == pytest.approx(w_ideal, rel=0.03)
        assert w_sum / second_moment_radius(cache.base.at(s_q))[0] == pytest.approx(math.sqrt(m2), rel=0.03)
        assert _power(f) == pytest.approx(p_in, rel=0.01)
    for mode, field_in in zip(cache.modes[1:], cache._fields, strict=True):
        out = cache.base.replay(field_in, s)
        assert _power(out) == pytest.approx(p_in, rel=0.01), (mode.m, mode.n)
        assert cache.warnings_at(s) != cache.base.warnings_at(s)  # replay notes (wider modes) reach the section
    codes = {code for code, _ in cache.warnings_at(s)}
    assert codes <= {"nyquist", "energy_loss", "window"}
