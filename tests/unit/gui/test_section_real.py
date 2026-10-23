"""gui/adapters/section_real: SectionResult from a FieldCache fake (W5 lane section-real)."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from optray.contracts.engine_api import S_CLAMPED_WARNING, ProgressUpdate
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import Field
from optray.gui.adapters.section_real import build_section, led_section_result

N = 64
D = 0.05  # mm/pixel


def _amp(w: float) -> np.ndarray:
    """Amplitude exp(-r^2/w^2): intensity exp(-2 r^2/w^2), 1/e^2 radius w."""
    x = (np.arange(N) - N / 2) * D
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    return np.exp(-r2 / w**2)


class FakeCache:
    def __init__(self, w: float = 0.4, dark: bool = False, preview: bool = False) -> None:
        self.w, self.dark, self.is_preview = w, dark, preview
        self.calls: list[float] = []

    def s_range(self) -> tuple[float, float]:
        return (0.0, 10.0)

    def at(self, s_mm: float) -> Field:
        self.calls.append(s_mm)
        u = np.zeros((N, N), np.complex64) if self.dark else (_amp(self.w) * 1j).astype(np.complex64)
        return Field(u=u, dx=D, dy=D, wl0_um=0.5, n=1.0, s_mm=s_mm, representation="plane",
                     ref_Q=None, ref_R=None, frame=IDENTITY_FRAME)  # fmt: skip

    def warnings_at(self, s_mm: float) -> list:
        return [("proxy", "p"), ("proxy", "p")]

    def medium_mask(self, s_mm: float) -> np.ndarray:
        m = np.zeros((N, N), bool)
        m[:, :4] = True
        return m

    def ideal_at(self, s_mm: float) -> np.ndarray:
        return np.zeros((N, N)) if self.dark else _amp(self.w) ** 2


def test_inside_range_matches_cache() -> None:
    r = build_section(FakeCache(), 5.0, (0.0, 10.0), 7, "auto")
    assert r.s_mm == 5.0 and r.generation == 7
    assert r.wave.shape == r.ideal.shape == r.medium_mask.shape == (N, N)
    np.testing.assert_allclose(r.wave, _amp(0.4) ** 2, atol=1e-6)
    assert r.medium_mask.dtype == np.bool_ and r.medium_mask[0, 0] and not r.medium_mask[0, -1]
    assert (r.dx_mm, r.dy_mm) == (D, D) and r.frame is IDENTITY_FRAME
    assert r.warnings == (("proxy", "p"),)  # deduplicated, no s_clamped
    for rad in (r.radius_wave_mm, r.radius_ideal_mm):
        assert rad == pytest.approx((0.4, 0.4), rel=0.03)


@pytest.mark.parametrize(("s_req", "expect"), [(-3.0, 0.0), (99.0, 10.0)])
def test_clamp_adds_warning_first(s_req: float, expect: float) -> None:
    cache = FakeCache()
    r = build_section(cache, s_req, (0.0, 10.0), 1, "full")
    assert r.s_mm == expect and cache.calls == [expect]
    assert r.warnings == (("s_clamped", S_CLAMPED_WARNING), ("proxy", "p"))


def test_clamp_uses_narrower_of_session_and_cache_range() -> None:
    r = build_section(FakeCache(), 8.0, (0.0, 6.0), 1, "auto")
    assert r.s_mm == 6.0 and r.warnings[0][0] == "s_clamped"


def test_dark_plane_radii_nan() -> None:
    r = build_section(FakeCache(dark=True), 2.0, (0.0, 10.0), 1, "auto")
    assert all(math.isnan(v) for v in (*r.radius_wave_mm, *r.radius_ideal_mm))


def test_preview_flag_and_nan_request() -> None:
    assert build_section(FakeCache(preview=True), 1.0, (0.0, 10.0), 1, "preview").is_preview
    with pytest.raises(ValueError, match="NaN"):
        build_section(FakeCache(), math.nan, (0.0, 10.0), 1, "auto")


def _update(image: np.ndarray | None, preview: bool = True) -> ProgressUpdate:
    return ProgressUpdate(kind="led_section", generation=4, progress=0.5, n_done=1, n_total=2, image=image,
                          dx_mm=D, dy_mm=D, is_preview=preview, done=False)  # fmt: skip


def test_led_section_result() -> None:
    img = _amp(0.4) ** 2
    r = led_section_result(_update(img), 3.5, IDENTITY_FRAME)
    assert r.s_mm == 3.5 and r.generation == 4 and r.is_preview and r.warnings == ()
    np.testing.assert_array_equal(r.wave, img)
    assert not r.ideal.any() and not r.medium_mask.any()
    assert r.radius_wave_mm == pytest.approx((0.4, 0.4), rel=0.03)
    assert all(math.isnan(v) for v in r.radius_ideal_mm)


def test_led_section_requires_image() -> None:
    with pytest.raises(ValueError, match="no image"):
        led_section_result(_update(None), 0.0, IDENTITY_FRAME)


class CancellableCache(FakeCache):
    """A v1.12 cache: ``at`` / ``warnings_at`` take the per-query token."""

    def __init__(self) -> None:
        super().__init__()
        self.tokens: list = []

    def at(self, s_mm: float, *, cancel=None) -> Field:
        self.tokens.append(("at", cancel))
        return super().at(s_mm)

    def warnings_at(self, s_mm: float, *, cancel=None) -> list:
        self.tokens.append(("warnings_at", cancel))
        return super().warnings_at(s_mm)


class _Tok:
    def is_cancelled(self) -> bool:
        return False


def test_cancel_is_forwarded_to_at_and_warnings_at() -> None:
    """v1.12 (CCR perf-session 1): the per-query token reaches both multi-transform queries."""
    cache, tok = CancellableCache(), _Tok()
    build_section(cache, 5.0, (0.0, 10.0), 1, "auto", cancel=tok)
    assert sorted(cache.tokens, key=str) == [("at", tok), ("warnings_at", tok)]
    cache.tokens.clear()
    build_section(cache, 5.0, (0.0, 10.0), 1, "auto")
    assert sorted(cache.tokens, key=str) == [("at", None), ("warnings_at", None)]


def test_a_cache_without_the_keyword_is_called_as_before() -> None:
    """A pre-v1.12 cache (no ``cancel`` keyword) still works when a token is given."""
    cache = FakeCache()
    r = build_section(cache, 5.0, (0.0, 10.0), 1, "auto", cancel=_Tok())
    assert cache.calls == [5.0] and r.warnings == (("proxy", "p"),)


class OverlapCache(FakeCache):
    """``at`` waits (bounded) for ``ideal_at`` and ``medium_mask`` to start: they overlap only if they run beside it."""

    def __init__(self) -> None:
        super().__init__()
        self.ideal_started, self.medium_started = threading.Event(), threading.Event()
        self.overlapped: list[bool] = []
        self.threads: dict[str, threading.Thread] = {}

    def at(self, s_mm: float) -> Field:
        self.overlapped.append(self.ideal_started.wait(2.0) and self.medium_started.wait(2.0))
        self.threads["at"] = threading.current_thread()
        return super().at(s_mm)

    def ideal_at(self, s_mm: float) -> np.ndarray:
        self.ideal_started.set()
        self.threads["ideal_at"] = threading.current_thread()
        return super().ideal_at(s_mm)

    def medium_mask(self, s_mm: float) -> np.ndarray:
        self.medium_started.set()
        self.threads["medium_mask"] = threading.current_thread()
        return super().medium_mask(s_mm)


def test_ideal_and_medium_run_beside_the_field_query() -> None:
    """W6 drain (GSM section p95): ``ideal_at`` and ``medium_mask`` run on helper threads while the caller runs the
    (mode-sum) ``warnings_at`` / ``at``, so the section costs about the field query alone. Same calls, same result."""
    cache = OverlapCache()
    r = build_section(cache, 5.0, (0.0, 10.0), 7, "auto")
    assert cache.overlapped == [True]
    assert cache.threads["at"] is threading.current_thread()
    assert cache.threads["ideal_at"] is not threading.current_thread()
    assert cache.threads["medium_mask"] is not threading.current_thread()
    ref = build_section(FakeCache(), 5.0, (0.0, 10.0), 7, "auto")
    for name in ("wave", "ideal", "medium_mask"):
        assert np.array_equal(getattr(r, name), getattr(ref, name))
    assert (r.radius_wave_mm, r.radius_ideal_mm, r.warnings) == (ref.radius_wave_mm, ref.radius_ideal_mm, ref.warnings)


def test_a_helper_error_reaches_the_caller() -> None:
    class Broken(FakeCache):
        def medium_mask(self, s_mm: float) -> np.ndarray:
            raise ZeroDivisionError("bad mask")

    with pytest.raises(ZeroDivisionError, match="bad mask"):
        build_section(Broken(), 5.0, (0.0, 10.0), 1, "auto")


def test_helper_tasks_run_with_an_fft_budget_of_one() -> None:
    """R8: a helper never splits work further (budget 1); the session caps the caller's own pool at 4 - 2."""
    from optray.wave import fft as wave_fft

    seen: list[int] = []

    class Probe(FakeCache):
        def ideal_at(self, s_mm: float) -> np.ndarray:
            seen.append(wave_fft.fft_threads())
            return super().ideal_at(s_mm)

    build_section(Probe(), 5.0, (0.0, 10.0), 1, "auto")
    assert seen == [1]


def test_a_cancelled_query_drops_its_helpers_and_leaks_no_thread() -> None:
    """A query cancelled inside ``at`` raises at once; its helpers are cancelled or ignored, and however many
    sections run, only the persistent pool's threads exist."""
    from concurrent.futures import CancelledError

    from optray.gui.adapters import section_real

    release = threading.Event()
    busy_helpers = threading.Semaphore(0)

    class Slow(FakeCache):
        def ideal_at(self, s_mm: float) -> np.ndarray:
            busy_helpers.release()
            release.wait(5.0)  # every pool thread busy: a later query's helpers stay queued
            return super().ideal_at(s_mm)

        medium_mask = ideal_at  # type: ignore[assignment]

    pool_threads = section_real._helpers._max_workers

    helper_calls: list[str] = []

    class Cancelled(FakeCache):
        def at(self, s_mm: float) -> Field:
            raise CancelledError("section cancelled")

        def ideal_at(self, s_mm: float) -> np.ndarray:
            helper_calls.append("ideal_at")
            return super().ideal_at(s_mm)

        def medium_mask(self, s_mm: float) -> np.ndarray:
            helper_calls.append("medium_mask")
            return super().medium_mask(s_mm)

    busy = [
        threading.Thread(target=build_section, args=(Slow(), 5.0, (0.0, 10.0), 1), daemon=True)
        for _ in range(pool_threads // section_real.SECTION_HELPER_THREADS)
    ]
    for t in busy:
        t.start()
    assert all(busy_helpers.acquire(timeout=5.0) for _ in range(pool_threads))  # every pool thread held
    with pytest.raises(CancelledError):
        build_section(Cancelled(), 5.0, (0.0, 10.0), 2, "auto")
    release.set()
    for t in busy:
        t.join(5.0)
        assert not t.is_alive()
    for _ in range(20):  # the pool drains: anything still queued for the cancelled query would have run by now
        build_section(FakeCache(), 5.0, (0.0, 10.0), 3, "auto")
    assert helper_calls == []  # its queued helpers were cancelled, never run
    helpers = [t for t in threading.enumerate() if t.name.startswith("optray-section")]
    assert len(helpers) <= pool_threads == 2 * section_real.SECTION_HELPER_THREADS


def test_a_cancelled_query_does_not_wait_for_its_running_helpers() -> None:
    """A query whose ``at`` raises returns at once, while its own helpers are still running; their results are
    ignored and the pool is free again once they end."""
    from concurrent.futures import CancelledError

    started, release = threading.Event(), threading.Event()

    class Running(FakeCache):
        def at(self, s_mm: float) -> Field:
            assert started.wait(5.0)  # the helper runs beside the query
            raise CancelledError("section cancelled")

        def ideal_at(self, s_mm: float) -> np.ndarray:
            started.set()
            release.wait(5.0)
            return super().ideal_at(s_mm)

    with pytest.raises(CancelledError):
        build_section(Running(), 5.0, (0.0, 10.0), 1, "auto")
    assert not release.is_set()  # returned while its helper still ran
    release.set()
    r = build_section(FakeCache(), 5.0, (0.0, 10.0), 2, "auto")
    assert r.generation == 2


def test_the_next_query_never_waits_for_a_failed_querys_running_helpers() -> None:
    """I6 R2 L3: a failed query's helpers that are still running (ignored) do not hold the next query, which gets
    its own helper slots; both results are the same as without the leftovers."""
    from concurrent.futures import CancelledError

    started = threading.Semaphore(0)
    release = threading.Event()

    class Leftover(FakeCache):
        def at(self, s_mm: float) -> Field:
            assert started.acquire(timeout=5.0) and started.acquire(timeout=5.0)  # both helpers running
            raise CancelledError("section cancelled")

        def ideal_at(self, s_mm: float) -> np.ndarray:
            started.release()
            release.wait(5.0)
            return super().ideal_at(s_mm)

        medium_mask = ideal_at  # type: ignore[assignment]

    with pytest.raises(CancelledError):
        build_section(Leftover(), 5.0, (0.0, 10.0), 1, "auto")
    done = threading.Event()
    out: list = []

    def nxt() -> None:
        out.append(build_section(FakeCache(), 5.0, (0.0, 10.0), 2, "auto"))
        done.set()

    threading.Thread(target=nxt, daemon=True).start()
    try:
        assert done.wait(5.0), "the next query waited for the failed query's helpers"  # hang guard
    finally:
        release.set()
    ref = build_section(FakeCache(), 5.0, (0.0, 10.0), 2, "auto")
    assert np.array_equal(out[0].ideal, ref.ideal) and np.array_equal(out[0].medium_mask, ref.medium_mask)
