"""ProfileView widget tests (pytest-qt, offscreen), developed against MockSession."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtGui

from optray.contracts.engine_api import (
    S_CLAMPED_WARNING,
    CacheStatus,
    ProgressUpdate,
    SectionResult,
    SessionPanel,
    SPanel,
)
from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import LedSource, Spectrum
from optray.engine.mock import MockSession
from optray.gui.led_feed import NO_ABCD_FOR_LED, LedFeed
from optray.gui.profile_view import ProfileView, chief_cuts

LED = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 40.0)

_TIMEOUT = 5000
_I4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def make_result(n: int = 32, generation: int = 1, s: float = 5.0, dx: float = 0.1, dy: float = 0.2) -> SectionResult:
    wave = np.arange(n * n, dtype=float).reshape(n, n)
    return SectionResult(
        s_mm=s,
        generation=generation,
        wave=wave,
        ideal=wave * 2.0,
        medium_mask=np.zeros((n, n), bool),
        dx_mm=dx,
        dy_mm=dy,
        frame=Frame(_I4),
        radius_wave_mm=(1.0, 2.0),
        radius_ideal_mm=(1.1, 2.1),
        is_preview=False,
    )


@pytest.fixture
def session():
    s = MockSession(step_s=0.0)
    yield s
    s.close()


@pytest.fixture
def view(qtbot):
    v = ProfileView()
    qtbot.addWidget(v)
    return v


def test_constructible_without_parent_and_implements_protocols(view):
    assert isinstance(view, SessionPanel)
    assert isinstance(view, SPanel)


def test_chief_cuts_pass_through_pixel_n_over_2():
    n = 8
    img = np.arange(n * n, dtype=float).reshape(n, n)
    (x, ix), (y, iy) = chief_cuts(img, 0.5, 2.0)
    assert np.array_equal(ix, img[4, :]) and np.array_equal(iy, img[:, 4])
    assert x[4] == 0.0 and y[4] == 0.0
    assert np.isclose(x[1] - x[0], 0.5) and np.isclose(y[1] - y[0], 2.0)


def test_set_result_plots_wave_and_ideal_profiles(view):
    r = make_result()
    assert view.set_result(r)
    (wx, wy), (ix, iy) = view.curves("x")
    assert np.array_equal(wy, r.wave[16, :]) and np.array_equal(iy, r.ideal[16, :])
    assert np.allclose(wx, (np.arange(32) - 16) * 0.1)
    (wx, wy), (ix, iy) = view.curves("y")
    assert np.array_equal(wy, r.wave[:, 16]) and np.allclose(wx, (np.arange(32) - 16) * 0.2)


def test_old_generation_result_is_dropped(view):
    assert view.set_result(make_result(generation=5, s=1.0))
    assert not view.set_result(make_result(generation=4, s=2.0))
    assert view.result().s_mm == 1.0


def test_status_text_has_radii_and_warnings(view):
    r = make_result()
    r2 = SectionResult(**{**r.__dict__, "warnings": (("s_clamped", S_CLAMPED_WARNING),), "is_preview": True})
    view.set_result(r2)
    text = view._status.text()
    assert "preview" in text and S_CLAMPED_WARNING in text and "w_wave" in text


def test_set_session_draws_from_mock(view, session):
    view.set_session(session)
    assert view.result() is not None
    assert view.curves("x")[0][1].size > 0


def test_set_current_s_fetches_that_section_without_emitting(view, session, qtbot):
    view.set_session(session)
    lo, hi = session.s_range()
    calls: list[float] = []
    real = session.section_at
    session.section_at = lambda s, **kw: (calls.append(s), real(s, **kw))[1]
    target = 0.5 * (lo + hi)
    with qtbot.assertNotEmitted(view.current_s_changed):
        view.set_current_s(target)
        assert view.current_s == pytest.approx(target)  # the cursor moves at once, the fetch is coalesced
        qtbot.waitUntil(lambda: calls == [target], timeout=_TIMEOUT)
    assert view.result().s_mm == pytest.approx(target)


def test_set_current_s_clamps_to_s_range(view, session):
    view.set_session(session)
    lo, hi = session.s_range()
    view.set_current_s(hi + 100.0)
    assert view.current_s == pytest.approx(hi)
    view.set_current_s(lo - 100.0)
    assert view.current_s == pytest.approx(lo)


def test_profile_changes_with_s(view, session, qtbot):
    view.set_session(session)
    lo, hi = session.s_range()
    view.set_current_s(lo)
    qtbot.waitUntil(lambda: view.result().s_mm == pytest.approx(lo), timeout=_TIMEOUT)
    a = view.curves("x")[0][1].copy()
    view.set_current_s(hi)
    qtbot.waitUntil(lambda: view.result().s_mm == pytest.approx(hi), timeout=_TIMEOUT)
    b = view.curves("x")[0][1]
    assert not np.array_equal(a, b)


def test_no_system_clears_plot(view, session):
    view.set_session(session)
    session._system = None
    view.refresh()
    assert view.result() is None
    assert view.curves("x")[0][1].size == 0


def test_replacement_session_resets_generation(view):
    view.set_result(make_result(generation=99))
    s2 = MockSession(step_s=0.0)
    try:
        view.set_session(s2)
        assert view.result().generation < 99
    finally:
        s2.close()


class _PreviewThenFull(MockSession):
    """First section is a preview, later ones full (as when the cache finishes)."""

    def __init__(self) -> None:
        super().__init__(step_s=0.0)
        self.n_calls = 0

    def section_at(self, s_mm, *, tier="auto"):
        self.n_calls += 1
        res = super().section_at(s_mm, tier=tier)
        return SectionResult(**{**res.__dict__, "is_preview": self.n_calls < 2})


def test_preview_is_upgraded_to_full_without_moving_the_cursor(view, qtbot):
    """Review R7 M3: like SectionView, poll until the preview is replaced."""
    s = _PreviewThenFull()
    view.set_session(s)
    assert view.result().is_preview
    qtbot.waitUntil(lambda: not view.result().is_preview, timeout=2_000)
    assert "(preview)" not in view._status.text()
    s.close()


class _Broken(MockSession):
    def section_at(self, s_mm, *, tier="auto"):
        raise ValueError("dark field")

    def s_range(self):
        raise ValueError("no range")


def test_engine_errors_are_shown_not_raised(view):
    """Review R7 M1: section_at / s_range errors stay inside the panel."""
    s = _Broken(step_s=0.0)
    view.set_session(s)
    assert "dark field" in view._status.text()
    view.set_current_s(3.0)
    assert "no range" in view._status.text()
    s.close()


# --- W6 gui-sections: coalesced fetches, terminal states (R3a M1), idle/LED (R3a L3), LedFeed, badge --------


class _Counting(MockSession):
    def __init__(self) -> None:
        super().__init__(step_s=0.0)
        self.calls: list[float] = []

    def section_at(self, s_mm, *, tier="auto"):
        self.calls.append(float(s_mm))
        return super().section_at(s_mm, tier=tier)


class _Terminal(_Counting):
    def __init__(self, state: str, has_preview: bool = True) -> None:
        super().__init__()
        self.state, self.has_preview = state, has_preview

    def cache_status(self):
        return CacheStatus(self.generation, self.state, "MemoryError: full grid")

    def section_at(self, s_mm, *, tier="auto"):
        if not self.has_preview:
            self.calls.append(float(s_mm))
            raise RuntimeError(f"no section cache ({self.state}): MemoryError: full grid")
        return super().section_at(s_mm, tier="preview")


class _Led(_Counting):
    def __init__(self) -> None:
        super().__init__()
        self.led_starts: list[float] = []
        self.led_callbacks: list = []

    @property
    def source(self):
        return LED

    def cache_status(self):
        return CacheStatus(self.generation, "idle", "LED source: sections come from start_led_section")

    def section_at(self, s_mm, *, tier="auto"):
        self.calls.append(float(s_mm))
        raise ValueError("LED source: sections come from start_led_section")

    def start_led_section(self, s_mm, on_progress):
        self.led_starts.append(float(s_mm))
        self.led_callbacks.append(on_progress)
        return self.generation


def test_rapid_moves_are_coalesced_into_one_fetch(view, qtbot):
    s = _Counting()
    view.set_session(s)
    s.calls.clear()
    lo, hi = s.s_range()
    for f in (0.1, 0.2, 0.3, 0.4, 0.5):
        view.set_current_s(lo + f * (hi - lo))
    final = lo + 0.5 * (hi - lo)
    qtbot.waitUntil(lambda: any(abs(c - final) < 1e-9 for c in s.calls), timeout=_TIMEOUT)
    assert len(s.calls) == 1
    s.close()


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_preview_is_still_shown_after_the_full_build_ended(view, state):
    """R3a M1: the session still serves the preview; the panel draws it and stops polling."""
    s = _Terminal(state)
    view.set_session(s)
    assert view.result() is not None and view.result().is_preview
    assert view.curves("x")[0][1].size > 0
    assert state in view._status.text() and "MemoryError" in view._status.text()
    assert not view._badge.isHidden()
    assert not view._poll_timer.isActive()
    s.close()


def test_terminal_state_without_a_preview_stops_polling(view):
    s = _Terminal("cancelled", has_preview=False)
    view.set_session(s)
    assert "unavailable" in view._status.text() and "MemoryError" in view._status.text()
    assert not view._poll_timer.isActive()
    s.close()


def test_led_source_without_a_feed_is_neutral_and_does_not_poll(view):
    """R3a L3."""
    s = _Led()
    view.set_session(s)
    assert "LED source" in view._status.text()
    assert "unavailable" not in view._status.text()
    assert not view._poll_timer.isActive()
    assert s.calls == []
    s.close()


def test_led_source_with_a_feed_plots_the_led_cuts_and_no_ideal(view, qtbot):
    s = _Led()
    feed = LedFeed()
    feed.set_session(s)
    view.attach_led_feed(feed)
    view.set_session(s)
    qtbot.waitUntil(lambda: bool(s.led_starts), timeout=_TIMEOUT)
    img = np.arange(16 * 16, dtype=float).reshape(16, 16)
    s.led_callbacks[-1](ProgressUpdate("led", s.generation, 0.1, 1, 9, img, 0.1, 0.2, True, False))
    qtbot.waitUntil(lambda: view.curves("x")[0][1].size > 0, timeout=_TIMEOUT)
    (wx, wy), (ix, iy) = view.curves("x")
    assert np.array_equal(wy, img[8, :]) and np.allclose(wx, (np.arange(16) - 8) * 0.1)
    assert iy.size == 0  # no ideal curve for an LED
    assert NO_ABCD_FOR_LED in view._status.text()
    assert not view._badge.isHidden()
    assert s.calls == []
    s.close()


def test_preview_badge_hidden_for_a_full_result(view):
    assert view.set_result(make_result())
    assert view._badge.isHidden()
    r = make_result()
    view.set_result(SectionResult(**{**r.__dict__, "is_preview": True}))
    assert not view._badge.isHidden() and "preview" in view._badge.text().lower()


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_theme_change_keeps_the_terminal_note(view, state):
    """I6 R2 L6: a palette change (dark <-> light) must not drop "full section <state>: ..."."""
    s = _Terminal(state)
    view.set_session(s)
    before = view._status.text()
    assert state in before and "MemoryError" in before
    dark = view.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128
    view.setPalette(QtGui.QPalette(QtGui.QColor("#fbfbfa" if dark else "#14171c")))
    assert view._status.text() == before
    assert not view._badge.isHidden()
    s.close()


def test_theme_change_keeps_a_status_message(view):
    """I6 re-verify N3 (regression guard): a message stays after a palette change."""
    s = _Terminal("failed", has_preview=False)
    view.set_session(s)
    before = view._status.text()
    assert "unavailable" in before
    dark = view.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128
    view.setPalette(QtGui.QPalette(QtGui.QColor("#fbfbfa" if dark else "#14171c")))
    assert view._status.text() == before
    assert view._badge.isHidden()
    s.close()


# --- W7: the z end is user-settable (v1.14 set_s_end); the view follows s_range changes -----------------------


class _Building(_Counting):
    def cache_status(self):
        return CacheStatus(self.generation, "building_preview", "preview")


def test_a_wider_z_range_lets_the_cursor_follow_past_the_old_end(view, qtbot):
    s = _Counting()
    view.set_session(s)
    _, hi = s.s_range()
    s.set_s_end(hi + 40.0)
    view.set_current_s(hi + 20.0)
    assert view.current_s == pytest.approx(hi + 20.0)
    qtbot.waitUntil(lambda: any(abs(c - (hi + 20.0)) < 1e-9 for c in s.calls), timeout=_TIMEOUT)
    s.close()


def test_a_shorter_z_range_clamps_the_cursor_while_the_cache_rebuilds(view):
    s = _Building()
    view.set_session(s)
    lo, hi = s.s_range()
    view.set_current_s(hi)
    new_hi = lo + 0.5 * (hi - lo)
    s.set_s_end(new_hi)
    view.set_session(s)  # main_window's refresh path after a setter
    assert view.current_s == pytest.approx(new_hi)
    assert "Building" in view._status.text()
    s.close()


def test_a_shorter_z_range_clamps_the_led_cursor(view, qtbot):
    s = _Led()
    feed = LedFeed()
    feed.set_session(s)
    view.attach_led_feed(feed)
    view.set_session(s)
    lo, hi = s.s_range()
    view.set_current_s(hi)
    qtbot.waitUntil(lambda: any(abs(x - hi) < 1e-9 for x in s.led_starts), timeout=_TIMEOUT)
    new_hi = lo + 0.5 * (hi - lo)
    s.set_s_end(new_hi)
    view.set_session(s)
    assert view.current_s == pytest.approx(new_hi)
    qtbot.waitUntil(lambda: any(abs(x - new_hi) < 1e-9 for x in s.led_starts), timeout=_TIMEOUT)
    s.close()
