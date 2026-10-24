"""SectionView widget tests (pytest-qt, offscreen), developed against MockSession."""

from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtGui

from optray.contracts.engine_api import CacheStatus, ProgressUpdate, SessionPanel, SPanel
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import LedSource, Spectrum
from optray.engine.mock import MockSession
from optray.gui.adapters.section_real import led_section_result
from optray.gui.led_feed import NO_ABCD_FOR_LED, LedFeed
from optray.gui.section_view import _THEMES, SectionView, _fmt_radius

LED = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 40.0)

_TIMEOUT = 5000
_TOL = 1e-6


class Recording(MockSession):
    def __init__(self) -> None:
        super().__init__(step_s=0.0)
        self.calls: list[float] = []
        self.override = None  # callable(result) -> result

    def section_at(self, s_mm, *, tier="auto"):
        res = super().section_at(s_mm, tier=tier)
        self.calls.append(res.s_mm)
        return self.override(res) if self.override else res


@pytest.fixture
def session():
    return Recording()


@pytest.fixture
def view(qtbot, session):
    v = SectionView()
    qtbot.addWidget(v)
    v.resize(900, 450)
    v.set_session(session)
    v.show()
    return v


def _mid(session, f=0.4):
    lo, hi = session.s_range()
    return lo + f * (hi - lo)


def test_protocols(view):
    assert isinstance(view, SessionPanel)
    assert isinstance(view, SPanel)


def test_constructible_without_parent_or_session(qtbot):
    v = SectionView(parent=None)
    qtbot.addWidget(v)
    v.set_current_s(3.0)
    v.refresh()  # no session: no-op
    assert v.current_s == 3.0 or v.current_s == pytest.approx(3.0)


def test_set_current_s_fetches_at_that_s_and_does_not_emit(qtbot, view, session):
    emitted = []
    view.current_s_changed.connect(emitted.append)
    s = _mid(session)
    view.set_current_s(s)
    qtbot.waitUntil(lambda: any(abs(c - s) < _TOL for c in session.calls), timeout=_TIMEOUT)
    assert view.current_s == pytest.approx(s)
    assert emitted == []


def test_rapid_moves_are_coalesced(qtbot, view, session):
    session.calls.clear()
    for f in (0.1, 0.2, 0.3, 0.4, 0.5):
        view.set_current_s(_mid(session, f))
    final = _mid(session, 0.5)
    qtbot.waitUntil(lambda: any(abs(c - final) < _TOL for c in session.calls), timeout=_TIMEOUT)
    assert len(session.calls) <= 2


def test_out_of_range_is_clamped(view, session):
    lo, hi = session.s_range()
    view.set_current_s(hi + 100.0)
    assert view.current_s == pytest.approx(hi)
    view.set_current_s(lo - 100.0)
    assert view.current_s == pytest.approx(lo)


def test_both_images_are_redrawn_inside_the_panel(qtbot, view, session, monkeypatch):
    redrawn = []
    original = pg.ImageItem.setImage

    def spy(self, *a, **k):
        redrawn.append(self)
        return original(self, *a, **k)

    monkeypatch.setattr(pg.ImageItem, "setImage", spy)
    s = _mid(session, 0.7)
    view.set_current_s(s)
    qtbot.waitUntil(lambda: len({id(i) for i in redrawn}) >= 2, timeout=_TIMEOUT)
    for item in redrawn:
        assert view.isAncestorOf(item.getViewWidget())


def test_images_show_the_session_arrays(qtbot, view, session):
    s = _mid(session)
    view.set_current_s(s)
    qtbot.waitUntil(lambda: any(abs(c - s) < _TOL for c in session.calls), timeout=_TIMEOUT)
    ref = session.section_at(s)
    np.testing.assert_allclose(view._images["wave"].image, ref.wave)
    np.testing.assert_allclose(view._images["ideal"].image, ref.ideal)
    # the pair shares one colour scale
    assert view._images["wave"].levels[1] == view._images["ideal"].levels[1]


def test_header_reports_s_and_radii(qtbot, view, session):
    s = _mid(session)
    view.set_current_s(s)
    qtbot.waitUntil(lambda: any(abs(c - s) < _TOL for c in session.calls), timeout=_TIMEOUT)
    qtbot.waitUntil(lambda: f"{s:.4g}" in view._header.text(), timeout=_TIMEOUT)
    assert "wave" in view._header.text() and "ideal" in view._header.text()


def test_missing_radius_is_handled(qtbot, view, session):
    session.override = lambda r: dataclasses.replace(r, radius_wave_mm=(float("nan"), float("nan")))
    s = _mid(session, 0.6)
    view.set_current_s(s)
    qtbot.waitUntil(lambda: "—" in view._header.text(), timeout=_TIMEOUT)


def test_fmt_radius_variants():
    assert _fmt_radius((1.0, 2.5)) == "1 × 2.5 mm"
    assert _fmt_radius(None) == "—"
    assert _fmt_radius((float("nan"), 1.0)) == "— × 1 mm"


def test_engine_error_does_not_crash(qtbot, view, session):
    def boom(_r):
        raise ValueError("dark field")

    session.override = boom
    view.set_current_s(_mid(session, 0.3))
    qtbot.waitUntil(lambda: "unavailable" in view._header.text(), timeout=_TIMEOUT)
    assert "dark field" in view._header.text()
    session.override = None  # recovers on the next move
    view.set_current_s(_mid(session, 0.5))
    qtbot.waitUntil(lambda: "unavailable" not in view._header.text(), timeout=_TIMEOUT)


def test_warnings_are_shown(qtbot, view, session):
    lo, hi = session.s_range()
    view.set_current_s(hi)
    session.override = lambda r: dataclasses.replace(r, warnings=(("s_clamped", "s 범위 밖: 경계로 고정"),))
    view.refresh()
    assert "경계" in view._notes.text()


def test_stale_generation_result_is_dropped(qtbot, view, session):
    shown = view._result
    session.override = lambda r: dataclasses.replace(r, generation=session.generation - 1)
    view.set_current_s(_mid(session, 0.2))
    qtbot.waitUntil(lambda: len(session.calls) >= 3, timeout=_TIMEOUT)  # polling keeps retrying
    assert view._result is shown
    session.override = None
    qtbot.waitUntil(lambda: view._result is not shown, timeout=_TIMEOUT)


def test_preview_polls_until_full(qtbot, view, session):
    state = {"preview": True}
    session.override = lambda r: dataclasses.replace(r, is_preview=state["preview"])
    view.refresh()
    assert view._poll_timer.isActive()
    state["preview"] = False
    qtbot.waitUntil(lambda: not view._poll_timer.isActive(), timeout=_TIMEOUT)
    assert "full" in view._header.text()


def test_session_replacement_redraws(qtbot, view):
    other = Recording()
    view.set_session(other)
    qtbot.waitUntil(lambda: len(other.calls) >= 1, timeout=_TIMEOUT)


def test_image_rect_places_pixel_centres_on_grid_convention(view, session):
    """Review R7 L3: pixel i is centred at (i - n/2) * d, matching ProfileView.chief_cuts."""
    view.set_current_s(_mid(session))
    view.refresh()
    res = view._result
    ny, nx = res.wave.shape
    rect = view._images["wave"].mapRectToParent(view._images["wave"].boundingRect())
    first_centre_x = rect.left() + 0.5 * res.dx_mm
    first_centre_y = rect.top() + 0.5 * res.dy_mm
    assert first_centre_x == pytest.approx((0 - nx / 2) * res.dx_mm, abs=_TOL)
    assert first_centre_y == pytest.approx((0 - ny / 2) * res.dy_mm, abs=_TOL)


# --- W6 gui-sections: terminal cache states (R3a M1), idle/LED (R3a L3), LedFeed, preview badge -------------


class Terminal(Recording):
    """The full build ended (failed / cancelled) in the current generation; the preview may still be served."""

    def __init__(self, state: str = "failed", has_preview: bool = True) -> None:
        super().__init__()
        self.state, self.has_preview = state, has_preview

    def cache_status(self):
        return CacheStatus(self.generation, self.state, "MemoryError: full grid")

    def section_at(self, s_mm, *, tier="auto"):
        if not self.has_preview:
            self.calls.append(float(s_mm))
            raise RuntimeError(f"no section cache ({self.state}): MemoryError: full grid")
        return super().section_at(s_mm, tier="preview")


class Idle(Recording):
    def cache_status(self):
        return CacheStatus(self.generation, "idle", "no source")


class LedRecording(Recording):
    """An LED-source session like engine.session: cache idle, section_at raises, LED jobs by callback."""

    def __init__(self) -> None:
        super().__init__()
        self.led = True
        self.led_starts: list[float] = []
        self.led_callbacks: list = []
        self.led_error: Exception | None = None

    @property
    def source(self):
        return LED if self.led else super().source

    def cache_status(self):
        if self.led:
            return CacheStatus(self.generation, "idle", "LED source: sections come from start_led_section")
        return super().cache_status()

    def section_at(self, s_mm, *, tier="auto"):
        if self.led:
            self.calls.append(float(s_mm))
            raise ValueError("LED source: sections come from start_led_section")
        return super().section_at(s_mm, tier=tier)

    def start_led_section(self, s_mm, on_progress):
        if self.led_error is not None:
            raise self.led_error
        self.led_starts.append(float(s_mm))
        self.led_callbacks.append(on_progress)
        return self.generation


def led_update(gen: int, *, n: int = 16, preview: bool = True, value: float = 2.0) -> ProgressUpdate:
    img = np.full((n, n), value)
    return ProgressUpdate("led", gen, 0.5, 1, 9, img, 0.05, 0.05, preview, not preview)


def _view(qtbot, session, feed=None) -> SectionView:
    v = SectionView()
    qtbot.addWidget(v)
    if feed is not None:
        feed.set_session(session)
        v.attach_led_feed(feed)
    v.set_session(session)
    v.show()
    return v


def _is_error_style(label) -> bool:
    return any(t["err"] in label.styleSheet() for t in _THEMES.values())


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_preview_is_still_shown_after_the_full_build_ended(qtbot, state):
    """R3a M1: the session serves the preview after a failed/cancelled full build; the panel draws it."""
    session = Terminal(state)
    v = _view(qtbot, session)
    assert session.calls, "section_at was not called in a terminal state"
    ref = session.section_at(session.calls[-1])
    np.testing.assert_allclose(v._images["wave"].image, ref.wave)
    assert ref.is_preview and not v._badge.isHidden() and "preview" in v._badge.text().lower()
    assert state in v._notes.text() and "MemoryError" in v._notes.text()
    assert not v._poll_timer.isActive()  # nothing more will come for this generation


def test_terminal_state_without_a_preview_shows_the_error_and_stops_polling(qtbot):
    session = Terminal("failed", has_preview=False)
    v = _view(qtbot, session)
    assert "unavailable" in v._header.text() and "MemoryError" in v._header.text()
    assert _is_error_style(v._header)
    assert not v._poll_timer.isActive()


def test_idle_cache_is_shown_neutrally_without_polling(qtbot):
    session = Idle()
    v = _view(qtbot, session)
    assert "no source" in v._header.text()
    assert not _is_error_style(v._header)
    assert not v._poll_timer.isActive()
    assert session.calls == []


def test_led_source_without_a_feed_shows_the_idle_reason_neutrally_and_stops_polling(qtbot):
    """R3a L3: no permanent error, no polling forever."""
    session = LedRecording()
    v = _view(qtbot, session)
    v.set_current_s(_mid(session))
    qtbot.waitUntil(lambda: not v._fetch_timer.isActive(), timeout=_TIMEOUT)
    assert "LED source" in v._header.text()
    assert not _is_error_style(v._header)
    assert not v._poll_timer.isActive()
    assert session.calls == []  # section_at would only raise for an LED source


def test_led_source_with_a_feed_draws_the_led_intensity_and_no_ideal(qtbot):
    session = LedRecording()
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    s = _mid(session)
    v.set_current_s(s)
    qtbot.waitUntil(lambda: any(abs(x - s) < _TOL for x in session.led_starts), timeout=_TIMEOUT)
    sent = led_update(session.generation)
    session.led_callbacks[-1](sent)
    qtbot.waitUntil(lambda: v._images["wave"].image is not None, timeout=_TIMEOUT)
    np.testing.assert_allclose(v._images["wave"].image, sent.image)
    assert v._images["ideal"].image is None
    assert NO_ABCD_FOR_LED in v._plots["ideal"].titleLabel.text
    assert "LED" in v._header.text() and not v._badge.isHidden()
    assert session.calls == []
    assert not v._poll_timer.isActive()


def test_led_preview_is_replaced_by_the_full_section(qtbot):
    session = LedRecording()
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    qtbot.waitUntil(lambda: bool(session.led_starts), timeout=_TIMEOUT)
    session.led_callbacks[-1](led_update(session.generation, n=16, preview=True))
    qtbot.waitUntil(lambda: v._images["wave"].image is not None, timeout=_TIMEOUT)
    session.led_callbacks[-1](led_update(session.generation, n=32, preview=False))
    qtbot.waitUntil(lambda: v._images["wave"].image.shape == (32, 32), timeout=_TIMEOUT)
    assert v._badge.isHidden()


def test_led_section_of_an_older_generation_is_not_drawn(qtbot):
    session = LedRecording()
    session.rebuild_cache()  # generation 1 -> 2
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    stale = led_section_result(led_update(session.generation - 1), 0.0, IDENTITY_FRAME)
    feed.section_updated.emit(stale)
    assert v._images["wave"].image is None


def test_led_start_failure_is_shown_as_an_error(qtbot):
    session = LedRecording()
    session.led_error = RuntimeError("LED path broke")
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    qtbot.waitUntil(lambda: "LED path broke" in v._header.text(), timeout=_TIMEOUT)
    assert _is_error_style(v._header)


def test_switching_back_to_a_laser_restores_the_ideal_panel(qtbot):
    session = LedRecording()
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    qtbot.waitUntil(lambda: bool(session.led_starts), timeout=_TIMEOUT)
    session.led_callbacks[-1](led_update(session.generation))
    qtbot.waitUntil(lambda: v._images["wave"].image is not None, timeout=_TIMEOUT)
    session.led = False
    session.rebuild_cache()  # a setter bumps the generation; main_window re-attaches the session
    v.set_session(session)
    qtbot.waitUntil(lambda: v._images["ideal"].image is not None, timeout=_TIMEOUT)
    assert NO_ABCD_FOR_LED not in v._plots["ideal"].titleLabel.text
    assert session.calls


def test_preview_badge_follows_the_tier(qtbot, view, session):
    state = {"preview": True}
    session.override = lambda r: dataclasses.replace(r, is_preview=state["preview"])
    view.refresh()
    assert not view._badge.isHidden() and "preview" in view._badge.text().lower()
    state["preview"] = False
    qtbot.waitUntil(lambda: view._badge.isHidden(), timeout=_TIMEOUT)


def test_a_status_message_hides_the_badge(qtbot, view, session):
    session.override = lambda r: dataclasses.replace(r, is_preview=True)
    view.refresh()
    assert not view._badge.isHidden()
    session._system = None
    view.refresh()
    assert view._badge.isHidden()


def _flip_palette(widget) -> None:
    """Send a PaletteChange (dark <-> light) as a system theme switch would."""
    dark = widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128
    widget.setPalette(QtGui.QPalette(QtGui.QColor("#fbfbfa" if dark else "#14171c")))


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_theme_change_keeps_the_terminal_note(qtbot, state):
    """I6 R2 L6: the redraw after a palette change must keep "full section <state>: ..."."""
    session = Terminal(state)
    v = _view(qtbot, session)
    before = v._notes.text()
    assert state in before and "MemoryError" in before
    _flip_palette(v)
    assert v._notes.text() == before
    assert not v._badge.isHidden()


def test_theme_change_keeps_a_message_shown_over_the_old_picture(qtbot):
    """I6 re-verify N3: "LED section failed: ..." must not turn back into the old picture's header."""
    session = LedRecording()
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    qtbot.waitUntil(lambda: bool(session.led_starts), timeout=_TIMEOUT)
    session.led_callbacks[-1](led_update(session.generation))
    qtbot.waitUntil(lambda: v._images["wave"].image is not None, timeout=_TIMEOUT)
    failed = ProgressUpdate(
        "led", session.generation, 0.5, 1, 9, None, 0.0, 0.0, False, True, failed=True,
        message="RuntimeError: LED path broke",
    )  # fmt: skip
    session.led_callbacks[-1](failed)
    qtbot.waitUntil(lambda: "LED section failed" in v._header.text(), timeout=_TIMEOUT)
    before = v._header.text()
    _flip_palette(v)
    assert v._header.text() == before
    assert _is_error_style(v._header)
    assert v._notes.text() == "" and v._badge.isHidden()
    assert v._images["wave"].image is not None  # the old picture stays under the message


def test_theme_change_keeps_the_error_style_of_a_message(qtbot):
    """I6 re-verify N3: a theme change re-applies the message with its error colour."""
    session = Terminal("failed", has_preview=False)
    v = _view(qtbot, session)
    before = v._header.text()
    assert "unavailable" in before and _is_error_style(v._header)
    _flip_palette(v)
    assert v._header.text() == before
    assert _is_error_style(v._header)


# --- W7: the z end is user-settable (v1.14 set_s_end); the view follows s_range changes -----------------------


class Building(Recording):
    """The cache of the current generation is still building (nothing servable yet)."""

    def cache_status(self):
        return CacheStatus(self.generation, "building_preview", "preview")


def test_a_wider_z_range_lets_the_cursor_follow_past_the_old_end(qtbot, view, session):
    _, hi = session.s_range()
    view.refresh()  # the view has seen the old range
    session.set_s_end(hi + 40.0)
    view.set_current_s(hi + 20.0)
    assert view.current_s == pytest.approx(hi + 20.0)
    qtbot.waitUntil(lambda: any(abs(c - (hi + 20.0)) < _TOL for c in session.calls), timeout=_TIMEOUT)
    qtbot.waitUntil(lambda: f"{hi + 20.0:.4g}" in view._header.text(), timeout=_TIMEOUT)


def test_a_shorter_z_range_clamps_the_cursor_while_the_cache_rebuilds(qtbot):
    session = Building()
    v = _view(qtbot, session)
    lo, hi = session.s_range()
    v.set_current_s(hi)
    v.refresh()
    new_hi = lo + 0.5 * (hi - lo)
    session.set_s_end(new_hi)
    v.set_session(session)  # main_window's refresh path after a setter
    assert v.current_s == pytest.approx(new_hi)
    assert "Building" in v._header.text()


def test_a_shorter_z_range_clamps_the_led_cursor(qtbot):
    session = LedRecording()
    feed = LedFeed()
    v = _view(qtbot, session, feed)
    lo, hi = session.s_range()
    v.set_current_s(hi)
    qtbot.waitUntil(lambda: any(abs(x - hi) < _TOL for x in session.led_starts), timeout=_TIMEOUT)
    new_hi = lo + 0.5 * (hi - lo)
    session.set_s_end(new_hi)
    v.set_session(session)
    assert v.current_s == pytest.approx(new_hi)
    qtbot.waitUntil(lambda: any(abs(x - new_hi) < _TOL for x in session.led_starts), timeout=_TIMEOUT)
