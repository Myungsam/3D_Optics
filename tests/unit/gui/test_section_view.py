"""SectionView widget tests (pytest-qt, offscreen), developed against MockSession."""
from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
import pytest

from optray.contracts.engine_api import SessionPanel, SPanel
from optray.engine.mock import MockSession
from optray.gui.section_view import SectionView, _fmt_radius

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
