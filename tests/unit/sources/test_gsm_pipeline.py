"""GsmPipeline against an in-test analytic pipeline (ASM free space + one thin lens) that implements the v1.9
C1/C2 Protocols; the real ``wave_pipeline`` is exercised in the AC runs once P1/P2 merge."""

import math
import threading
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
    PropResult,
    ReplayableFieldCache,
)
from optray.sources import gsm_pipeline
from optray.sources.gsm_pipeline import GsmPipeline
from optray.wave.fft import fft_threads
from optray.wave.metrics import second_moment_radius

WL_UM = 0.633
HANG_S = 120.0  # gated-thread tests: a deadlock fails after this, it never orders anything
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

    def at(self, s_mm: float, *, cancel=None) -> Field:
        return self._run(self.field, s_mm)

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        self.replays += 1
        return self._run(field_in, out_s_mm)

    def replay_warnings(self) -> list:
        return []

    def warnings_at(self, s_mm: float, *, cancel=None) -> list:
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
    def __init__(self, laser, window_mm, f_mm, s_lens, input_field, s_in=None, cache_cls=None) -> None:
        self.laser, self.window, self.f, self.s_lens, self.input_field = laser, window_mm, f_mm, s_lens, input_field
        self.s_in, self.cache_cls = s_in, cache_cls or _FakeCache

    def input_plane(self, preview: bool = False) -> InputPlane:
        s_in = self.laser.waist_s_mm if self.s_in is None else self.s_in
        window = self.window
        if window is None:  # the real pipeline's rule: half-width 3 w(s_in) of the source's own coherent beam
            z = s_in - self.laser.waist_s_mm
            w0 = self.laser.w0_mm[0]
            window = 6.0 * w0 * math.sqrt(1.0 + (WL * z / (math.pi * w0 * w0)) ** 2)
        d = window / N
        return InputPlane(s_in, IDENTITY_FRAME, 1.0, d, d, (N, N))

    def build_cache(self, cancel=None, preview=False) -> _FakeCache:
        field, pilot = self.input_field
        return self.cache_cls(self.input_plane(), field, pilot, self.f, self.s_lens)


class _Recorder:
    """Factory that records the constructed pipelines."""

    def __init__(
        self, window_mm: float | None, f_mm: float = math.inf, s_lens: float = 0.0, s_in=None, cache_cls=None
    ) -> None:
        self.window, self.f, self.s_lens, self.s_in, self.cache_cls = window_mm, f_mm, s_lens, s_in, cache_cls
        self.sources: list[LaserSource] = []

    def __call__(self, system, glass, source, grid, surface_model="ray", *, input_field=None):
        self.sources.append(source)
        return _FakePipeline(source, self.window, self.f, self.s_lens, input_field, self.s_in, self.cache_cls)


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
    assert rec.sources[-1].w0_mm[0] == pytest.approx(
        0.3 * math.sqrt(5.0 / 1.2)
    )  # true radius x widest-mode factor (K = 3)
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
    for mode in cache.modes[1:]:
        field_in = cache._mode_field(mode)
        out = cache.base.replay(field_in, s)
        assert _power(out) == pytest.approx(p_in, rel=0.01), (mode.m, mode.n)
    merged = cache.warnings_at(s)
    assert all(w in merged for w in cache.base.warnings_at(s))  # base warnings kept, replay notes only added


# --- I5 R1 fix round -------------------------------------------------------------------------------------


def _hg_power_ratio_shortfall(cache) -> float:
    """1 - weighted mean of (sampled P_mn / P_00) / (2^(m+n) m! n!): the power the input window cuts."""
    from scipy.special import eval_hermite  # noqa: PLC0415

    f0 = cache.field0
    ny, nx = f0.u.shape
    gx, gy = np.abs(f0.u[ny // 2, :]), np.abs(f0.u[:, nx // 2])
    b = np.linalg.inv(np.asarray(cache.pilot0.Q)).imag
    wx = math.sqrt(-2.0 / (cache.pilot0.k0_per_mm * b[0, 0]))
    wy = math.sqrt(-2.0 / (cache.pilot0.k0_per_mm * b[1, 1]))
    x = (np.arange(nx) - nx // 2) * f0.dx
    y = (np.arange(ny) - ny // 2) * f0.dy
    short = 0.0
    for mode in cache.modes:
        rx = np.sum(eval_hermite(mode.m, math.sqrt(2) * x / wx) ** 2 * gx**2) / np.sum(gx**2)
        ry = np.sum(eval_hermite(mode.n, math.sqrt(2) * y / wy) ** 2 * gy**2) / np.sum(gy**2)
        ana = 2.0 ** (mode.m + mode.n) * math.factorial(mode.m) * math.factorial(mode.n)
        short += mode.weight * (1.0 - rx * ry / ana)
    return short


def test_window_covers_the_true_gsm_beam_far_from_the_waist():
    """H1: w0 = 2 um, M² = 3, waist 4 mm before SURF 1 -> input plane 6 mm from the waist (far field)."""
    laser = LaserSource(WL_UM, (0.002, 0.002), -4.0, (3.0, 3.0))
    _, cache = _build(laser, _Recorder(None, s_in=-10.0))
    assert _hg_power_ratio_shortfall(cache) < 0.01
    assert not [w for w in cache.warnings_at(-5.0) if w[0] == "energy_loss"]


def test_window_loss_is_reported_as_energy_loss():
    laser = _laser(m2=(3.0, 3.0), w0=0.3, waist=0.0)
    _, cache = _build(laser, _Recorder(0.5))  # a 0.5 mm window cuts the M² = 3 beam
    assert any(code == "energy_loss" for code, _ in cache.warnings_at(0.0))


def test_preview_keeps_m2_exact_with_four_modes_per_axis():
    """M1: 16 modes, beta' re-solved so the effective M² equals the nominal one (it was 2.47 for M² = 3)."""
    laser = _laser(m2=(3.0, 3.0), w0=0.3, waist=0.0)
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=_Recorder(16.0))  # type: ignore[arg-type]
    cache = pipe.build_cache(preview=True)
    assert len(cache.modes) <= MAX_REALTIME_MODES
    assert sum(m.weight for m in cache.modes) == pytest.approx(1.0)
    assert sum(m.weight * (2 * m.m + 1) for m in cache.modes) == pytest.approx(3.0, rel=1e-6)
    assert sum(m.weight * (2 * m.n + 1) for m in cache.modes) == pytest.approx(3.0, rel=1e-6)
    assert not [w for w in cache.warnings_at(0.0) if w[0] == "energy_loss"]


def test_preview_warns_when_four_modes_cannot_reach_m2():
    laser = _laser(m2=(5.0, 5.0), w0=0.3, waist=0.0)
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=_Recorder(16.0))  # type: ignore[arg-type]
    cache = pipe.build_cache(preview=True)
    assert any(code == "energy_loss" for code, _ in cache.warnings_at(0.0))


class _OtherPitchCache(_FakeCache):
    """replay lands on a grid of twice the pitch (the replay contract allows a different pitch)."""

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        f = super().replay(field_in, out_s_mm)
        return replace(f, u=np.ascontiguousarray(f.u[::2, ::2]), dx=2 * f.dx, dy=2 * f.dy)


def test_off_grid_replay_is_resampled_not_raised():
    """M2: modes 1+ on another grid go through resample_to_grid onto mode 0's grid."""
    laser = _laser(m2=(1.2, 1.2), w0=0.3, waist=0.0)
    z = 3.0 * math.pi * 0.09 / (1.2 * WL)
    w_exp = 0.3 * math.sqrt(1.0 + (1.2 * WL * z / (math.pi * 0.09)) ** 2)
    _, cache = _build(laser, _Recorder(16.0, cache_cls=_OtherPitchCache))
    f = cache.at(z)
    assert f.u.shape == (N, N)
    assert second_moment_radius(f)[0] == pytest.approx(w_exp, rel=0.03)
    assert _power(f) == pytest.approx(_power(cache.field0), rel=0.01)


@pytest.mark.parametrize("z_zr", [0.0, 3.0])
def test_m2_three_width_pins_the_hermite_argument(z_zr):
    """M4: K = 10 per axis; a wrong Hermite width (x1.15) changes the second moment by several percent."""
    m2, w0 = 3.0, 0.3
    zr = math.pi * w0**2 / (m2 * WL)
    z = z_zr * zr
    w_exp = w0 * math.sqrt(1.0 + (m2 * WL * z / (math.pi * w0**2)) ** 2)
    _, cache = _build(_laser(m2=(m2, m2), w0=w0, waist=0.0), _Recorder(24.0))
    wx, wy = second_moment_radius(cache.at(z))
    assert wx == pytest.approx(w_exp, rel=0.02)
    assert wy == pytest.approx(w_exp, rel=0.02)


class _Token:
    flag = False

    def is_cancelled(self) -> bool:
        return self.flag


def test_at_is_cancellable_and_large_m2_builds_on_the_full_tier():
    laser = _laser(m2=(12.0, 12.0), w0=0.3, waist=0.0)  # per-axis cap instead of a ValueError
    tok = _Token()
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=_Recorder(30.0))  # type: ignore[arg-type]
    cache = pipe.build_cache(tok)  # type: ignore[arg-type]
    assert MAX_REALTIME_MODES < len(cache.modes) <= 1024
    tok.flag = True
    with pytest.raises(CancelledError):
        cache.at(1.0)


class _CancelAfter(_FakeCache):
    """Sets ``token`` once ``after`` replays are done (a cancel arriving mid-query)."""

    token: _Token | None = None
    after = 0

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        out = super().replay(field_in, out_s_mm)
        if self.token is not None and self.replays >= self.after:
            self.token.flag = True
        return out


def test_at_takes_a_per_query_cancel_token_checked_per_mode():
    # I5 re-review N2: the build token is never set once the build has finished, so a section must be
    # cancellable through its own token; a cancelled query leaves the LRU alone and the next query works
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_CancelAfter))
    base = cache.base
    query = _Token()
    base.token, base.after = query, 2
    with pytest.raises(CancelledError):
        cache.at(5.0, cancel=query)
    assert base.replays < len(cache.modes) - 1  # stopped between modes, not after the whole sum
    base.token = None
    with pytest.raises(CancelledError):
        cache.warnings_at(5.0, cancel=query)  # still set
    done = base.replays
    field = cache.at(5.0)  # no token: the build token only (never set), computed afresh
    assert base.replays == done + len(cache.modes) - 1 and _power(field) > 0.0
    assert cache.at(5.0, cancel=query) is field  # an LRU hit needs no work, so it is never cancelled


def test_mode_replays_on_the_pool_sum_in_mode_order():
    # W6 perf: the modes replay on wave.fft.thread_map, the sum is taken in mode order (the serial bits)
    _, cache = _build(_laser(m2=(1.5, 1.5)), _Recorder(3.0, f_mm=50.0, s_lens=0.0))
    s = 30.0
    total = cache.modes[0].weight * np.abs(cache.base.at(s).u.astype(np.complex128)) ** 2
    for mode in cache.modes[1:]:
        total += mode.weight * np.abs(cache.base.replay(cache._mode_field(mode), s).u.astype(np.complex128)) ** 2
    assert len(cache.modes) > fft_threads()  # several modes per pool thread
    np.testing.assert_array_equal(cache.at(s).u, np.sqrt(total).astype(FIELD_DTYPE))


class _MemoCache(_FakeCache):
    """``replay(..., memo=)`` as PipelineCache has it: records which memo dict and input object each call used."""

    calls: list = []

    def replay(self, field_in: Field, out_s_mm: float, *, memo: dict | None = None) -> Field:
        _MemoCache.calls.append((id(field_in), id(memo)))
        return super().replay(field_in, out_s_mm)


def test_each_mode_keeps_one_input_field_and_one_memo_across_queries():
    # W6: a mode replays the same Field object with the same memo on every plane (the memo is keyed by identity)
    _MemoCache.calls = []
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_MemoCache))
    for s in (5.0, 9.0, 13.0):
        cache.at(s)
    per_query = len(cache.modes) - 1
    assert len(_MemoCache.calls) == 3 * per_query
    first = sorted(_MemoCache.calls[:per_query])
    assert sorted(_MemoCache.calls[per_query : 2 * per_query]) == first == sorted(_MemoCache.calls[2 * per_query :])
    assert len({m for _, m in first}) == per_query and None not in {m for _, m in first}


def test_large_mode_sets_keep_no_memo():
    _MemoCache.calls = []
    laser = _laser(m2=(12.0, 12.0), w0=0.3, waist=0.0)
    pipe = GsmPipeline(object(), object(), laser, GridSpec(), pipeline_factory=_Recorder(30.0, cache_cls=_MemoCache))  # type: ignore[arg-type]
    cache = pipe.build_cache(preview=False)
    assert len(cache.modes) > gsm_pipeline.MEMO_MAX_MODES and not cache._memo_ok


def test_real_memo_sum_is_bit_identical_to_plain_replays(la1131, glass):
    # the memo path (perf-cache replay memo) against the plain replay of every mode, object and image side and in glass
    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (1.2, 1.2))
    cache = GsmPipeline(la1131, glass, laser, REAL_GRID).build_cache()
    assert cache._memo_ok
    for s in (-10.0, 2.0, 30.0, 40.0):
        total = cache.modes[0].weight * np.abs(cache.base.at(s).u.astype(np.complex128)) ** 2
        for mode in cache.modes[1:]:
            f = cache.base.replay(cache._mode_field(mode), s)
            total += mode.weight * np.abs(f.u.astype(np.complex128)) ** 2
        np.testing.assert_array_equal(cache.at(s).u, np.sqrt(total).astype(FIELD_DTYPE))


class _FillingMemoCache(_FakeCache):
    """A memo that grows by one stored plane per replay, like PipelineCache's ``("in", j)`` entries; records
    whether each mode input came with a memo."""

    calls: list = []

    def replay(self, field_in: Field, out_s_mm: float, *, memo: dict | None = None) -> Field:
        _FillingMemoCache.calls.append((id(field_in), memo is not None))
        if memo is not None:
            memo[("in", len(memo))] = (replace(field_in, u=field_in.u.copy()), ())  # a new plane each time
        return super().replay(field_in, out_s_mm)


def test_memos_stay_within_the_byte_budget_and_light_modes_replay_plainly(monkeypatch):
    # lead (W6): GSM_MEMO_MAX_BYTES bounds the memos of one cache; the heaviest modes keep theirs, the sum is unchanged
    plane = N * N * np.dtype(FIELD_DTYPE).itemsize  # one stored plane
    monkeypatch.setattr(gsm_pipeline, "GSM_MEMO_MAX_BYTES", 5 * plane)
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_FillingMemoCache))
    _, free = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0))  # no memo at all
    for s in (5.0, 9.0):
        _FillingMemoCache.calls = []
        np.testing.assert_array_equal(cache.at(s).u, free.at(s).u)
        assert cache.memo_bytes() <= gsm_pipeline.GSM_MEMO_MAX_BYTES
    # each kept mode holds its input + one plane per query: two modes fit after the first query, one after the second
    assert sorted(cache._memos) == [1] and cache._plain == set(range(2, len(cache.modes)))
    with_memo = [m for _, m in _FillingMemoCache.calls]
    assert with_memo.count(True) == 2  # the second query used the two memos the first one kept, then mode 2 dropped


def _ideal_wave5(cache, s_mm):
    """The wave-5 ``GsmCache.ideal_at`` (order-3 ``map_coordinates`` on mgrid coordinates): the oracle."""
    from scipy.ndimage import map_coordinates  # noqa: PLC0415

    pilot_i = np.asarray(cache.base.ideal_at(s_mm), dtype=np.float64)
    ny, nx = pilot_i.shape
    row, col = np.mgrid[0:ny, 0:nx].astype(np.float64)
    cy, cx = ny // 2, nx // 2
    src = (cy + (row - cy) / math.sqrt(cache.m2[1]), cx + (col - cx) / math.sqrt(cache.m2[0]))
    out = np.clip(map_coordinates(pilot_i, src, order=3, mode="nearest"), 0.0, None)
    total = float(out.sum())
    return out * (float(pilot_i.sum()) / total) if total > 0.0 else out


@pytest.mark.parametrize("part", ["LA1131", "45-089", "AL100200G"])
@pytest.mark.parametrize("preview", [True, False])
def test_ideal_stretch_matches_the_wave5_map_coordinates_form(part, preview, glass):
    # lead-approved W6 numeric change: affine_transform instead of map_coordinates, <= 1e-12 of the peak
    from pathlib import Path  # noqa: PLC0415

    from optray.zmx.load import load_zmx  # noqa: PLC0415

    system = load_zmx(Path(__file__).resolve().parents[2] / "data" / "zmx" / f"{part}.zmx").system
    wl = system.wavelengths_um[system.primary_wl_index]
    laser = LaserSource(wl, (1.0, 1.0), -50.0, (1.2, 1.5))  # anisotropic: the two axes stretch differently
    cache = GsmPipeline(system, glass, laser, REAL_GRID).build_cache(preview=preview)
    lo, hi = cache.s_range()
    for s in (lo + 0.3 * (hi - lo), hi):
        got, ref = cache.ideal_at(s), _ideal_wave5(cache, s)
        assert got.shape == ref.shape
        assert np.max(np.abs(got - ref)) <= 1e-12 * np.max(ref)


class _InGlassMemoCache(_FakeCache):
    """A memo like PipelineCache's: the input under "input", an ``("in", j)`` Field entry and an in-glass
    ``("entry", j, g)`` entry stored as a PropResult (whose field and extras hold arrays too)."""

    def replay(self, field_in: Field, out_s_mm: float, *, memo: dict | None = None) -> Field:
        if memo is not None and not memo:
            memo["cache"], memo["input"] = self, field_in
            plane = replace(field_in, u=field_in.u.copy())
            entry = PropResult(replace(field_in, u=field_in.u.copy()), self.pilot, {"waist": plane})
            memo[("in", 1)] = (plane, ())
            memo[("entry", 1, 0)] = (entry, ())
        return super().replay(field_in, out_s_mm)


def test_memo_bytes_count_every_stored_array_including_in_glass_entries(monkeypatch):
    # I6 R1 M1: an in-glass entry (a PropResult) holds its field and extras; every distinct array counts once
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_InGlassMemoCache))
    cache.at(5.0)
    plane = N * N * np.dtype(FIELD_DTYPE).itemsize
    kept = len(cache._memos)
    assert kept == len(cache.modes) - 1
    # per mode: its input, the ("in", 1) plane (also the entry's extras["waist"]) and the entry's own field, plus the
    # entry's small pilot arrays (a 2x2 Q)
    assert kept * 3 * plane <= cache.memo_bytes() <= kept * (3 * plane + 1024)
    monkeypatch.setattr(gsm_pipeline, "GSM_MEMO_MAX_BYTES", 4 * plane)  # fits one mode only when the entry counts
    _, capped = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_InGlassMemoCache))
    capped.at(5.0)
    assert sorted(capped._memos) == [1] and capped.memo_bytes() <= gsm_pipeline.GSM_MEMO_MAX_BYTES


class _OneThreadMemoCache(_FakeCache):
    """Records any memo entered by two threads at once. Query-A replays (``out_s_mm == A_S``) block: the one of
    mode ``FIRST`` until ``first`` is set, every other until ``rest`` is set; query B never blocks."""

    A_S, FIRST = 5.0, 1
    cond = threading.Condition()
    first, rest = threading.Event(), threading.Event()
    active: dict = {}  # id(memo) -> threads inside a replay with it
    entered_a = 0
    violations: list = []
    owner = None  # the GsmCache, to tell a memo's mode

    def replay(self, field_in: Field, out_s_mm: float, *, memo: dict | None = None) -> Field:
        cls = _OneThreadMemoCache
        me = threading.get_ident()
        with cls.cond:
            if memo is not None:
                inside = cls.active.setdefault(id(memo), set())
                if inside:
                    cls.violations.append((id(memo), sorted(inside), me))
                inside.add(me)
            if out_s_mm == cls.A_S:
                cls.entered_a += 1
            cls.cond.notify_all()
        try:
            if out_s_mm == cls.A_S:
                k = next(k for k, (_, m) in cls.owner._memos.items() if m is memo)
                assert (cls.first if k == cls.FIRST else cls.rest).wait(HANG_S)
            return super().replay(field_in, out_s_mm)
        finally:
            with cls.cond:
                if memo is not None:
                    cls.active[id(memo)].discard(me)
                cls.cond.notify_all()


def test_a_cancelled_query_never_shares_a_mode_memo_with_the_next_query(monkeypatch):
    # I6 R1 L2: after a cancel, the cancelled query's running mode tasks still hold their memos; the next query's
    # task for the same mode must wait for them (the replay memo contract: one thread at a time). Lock order: a mode
    # lock is never held while the cache's RLock is requested. Ordering is by events only; HANG_S just turns a
    # deadlock into a failure. The pool (8 workers) and the query budget (4 chunks) are fixed here, so the scenario
    # (3 leftover tasks of A + 4 chunks of B at once) is the same on any core count.
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from optray.wave import fft as wfft  # noqa: PLC0415
    from optray.wave.fft import fft_threads_scope  # noqa: PLC0415

    pool = ThreadPoolExecutor(8, thread_name_prefix="test-gsm-l2")
    monkeypatch.setattr(wfft, "_pool", pool)
    cls = _OneThreadMemoCache
    cls.first.clear()
    cls.rest.clear()
    cls.active, cls.violations, cls.entered_a = {}, [], 0
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_OneThreadMemoCache))
    assert len(cache.modes) - 1 == 8  # 8 replays: four chunks of two
    cls.owner = cache
    trying = threading.Event()  # query B reached a mode lock a leftover task holds (the fixed code has them)
    held = threading.local()  # mode locks this thread holds
    order_violations: list = []

    class _Seen:
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            if self.inner.locked():
                trying.set()
                with cls.cond:
                    cls.cond.notify_all()
            self.inner.acquire()
            held.n = getattr(held, "n", 0) + 1

        def __exit__(self, *exc):
            held.n -= 1
            self.inner.release()

    class _OrderedRLock:
        """The cache's RLock, recording a request made while this thread holds a mode lock (the wrong order)."""

        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            if getattr(held, "n", 0):
                order_violations.append(threading.get_ident())
            return self.inner.__enter__()

        def __exit__(self, *exc):
            return self.inner.__exit__(*exc)

    for k, lock in dict(getattr(cache, "_memo_locks", {})).items():
        cache._memo_locks[k] = _Seen(lock)
    cache._lock = _OrderedRLock(cache._lock)
    token = _Token()
    done = {"a": None, "b": None}

    def query(name, s, cancel):
        with fft_threads_scope(4):  # four chunks of two modes, whatever the default budget
            try:
                cache.at(s, cancel=cancel)
                done[name] = "ok"
            except CancelledError:
                done[name] = "cancelled"
        with cls.cond:
            cls.cond.notify_all()

    def wait_for(predicate):
        with cls.cond:
            assert cls.cond.wait_for(predicate, HANG_S)

    a = threading.Thread(target=query, args=("a", cls.A_S, token))
    b = threading.Thread(target=query, args=("b", 9.0, None))
    try:
        a.start()
        wait_for(lambda: cls.entered_a == 4)  # each chunk's first mode is inside its replay
        token.flag = True
        cls.first.set()  # chunk 1 ends its mode, sees the cancel before its next one: query A raises
        wait_for(lambda: done["a"] is not None)
        assert done["a"] == "cancelled"
        b.start()
        wait_for(lambda: done["b"] is not None or cls.violations or trying.is_set())
    finally:
        cls.first.set()
        cls.rest.set()  # the leftover tasks of A end
        a.join(HANG_S)
        if b.is_alive() or b.ident is not None:
            b.join(HANG_S)
        pool.shutdown(wait=True)
    assert cls.violations == []  # no memo ever had two threads inside a replay
    assert done["b"] == "ok"
    assert trying.is_set()  # not trivial: B did meet a mode a leftover of A still held
    assert order_violations == []


def test_a_leftover_task_does_not_recreate_a_memo_trimmed_while_it_waited():
    # W7 wave L7: a cancelled query's task passed the "plain?" check, then waited for its mode lock while the next
    # query trimmed that mode's memo and marked it plain; it must not store a fresh memo for the plain mode.
    # Ordering is by events only (HANG_S turns a deadlock into a failure).
    _MemoCache.calls = []
    _, cache = _build(_laser(m2=(1.2, 1.2)), _Recorder(3.0, cache_cls=_MemoCache))
    cache.at(5.0)  # every mode has its memo now
    k = 3
    inner = cache._memo_locks[k]
    waiting = threading.Event()

    class _Announce:
        def __enter__(self):
            waiting.set()
            inner.acquire()

        def __exit__(self, *exc):
            inner.release()

    inner.acquire()  # the next query's trim holds mode k
    cache._memo_locks[k] = _Announce()
    _MemoCache.calls = []
    task = threading.Thread(target=cache._replay_mode, args=(k, cache.modes[k], 9.0, gsm_pipeline._Either()))
    task.start()
    assert waiting.wait(HANG_S)  # the leftover task is past its plain check, at the lock
    del cache._memos[k]  # the trim drops mode k ...
    cache._plain.add(k)  # ... and marks it plain
    inner.release()
    task.join(HANG_S)
    assert not task.is_alive()
    assert k not in cache._memos  # not re-created for a plain mode
    assert _MemoCache.calls and _MemoCache.calls[-1][1] == id(None)  # the task replayed plainly


def test_s_end_reaches_the_base_pipeline_and_extends_the_gsm_range(la1131, glass):
    # W7 (contract v1.14 set_s_end): GsmPipeline forwards s_end_mm to its base WavePipeline, so an M² > 1 laser's
    # cache covers the user's z range past the image label; the planes of the old range keep their bits
    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (1.2, 1.2))
    plain = GsmPipeline(la1131, glass, laser, REAL_GRID).build_cache()
    lo, hi = plain.s_range()
    s_end = hi + 25.0
    longer = GsmPipeline(la1131, glass, laser, REAL_GRID, s_end_mm=s_end).build_cache()
    assert longer.s_range() == pytest.approx((lo, s_end))
    for s in (hi + 10.0, s_end):  # served inside the range: a real plane, not a clamp or an extrapolation
        field = longer.at(s)
        assert field.s_mm == pytest.approx(s) and _power(field) > 0.0
    for s in (lo + 0.25 * (hi - lo), 0.5 * (lo + hi), hi):
        np.testing.assert_array_equal(longer.at(s).u, plain.at(s).u)


class _CancelAfterChecks:
    """A token that turns cancelled after its first ``free`` checks (count based, no clock)."""

    def __init__(self, free):
        self.free, self.calls, self.lock = free, 0, threading.Lock()

    def is_cancelled(self):
        with self.lock:
            self.calls += 1
            return self.calls > self.free


def test_an_in_glass_gsm_query_stops_its_mode_0_plane_at_the_next_poll(la1131, glass):
    # W7 round 2 R2-L1: the query's token reaches base.at / base.warnings_at, so a cancel during a new in-glass
    # section stops mode 0's a2 element entry and hop at the next poll (9 polls there; the mode replays poll none);
    # nothing partial is stored and a later query equals a fresh cache's bit for bit
    laser = LaserSource(WL_UM, (1.0, 1.0), -20.0, (1.2, 1.2))
    cache = GsmPipeline(la1131, glass, laser, REAL_GRID).build_cache()
    s_glass = 2.0  # inside LA1131 (0 .. 5.34)
    token = _CancelAfterChecks(1)  # the query's own first check passes; every later one is set
    with pytest.raises(CancelledError):
        cache.at(s_glass, cancel=token)
    assert s_glass not in cache.base._lru  # mode 0's plane stopped inside base.at: nothing stored
    assert s_glass not in cache._lru
    with pytest.raises(CancelledError):
        cache.warnings_at(s_glass, cancel=_CancelAfterChecks(0))
    assert s_glass not in cache.base._lru
    fresh = GsmPipeline(la1131, glass, laser, REAL_GRID).build_cache()
    np.testing.assert_array_equal(cache.at(s_glass).u, fresh.at(s_glass).u)
