"""ProfileView widget tests (pytest-qt, offscreen), developed against MockSession."""
from __future__ import annotations

import numpy as np
import pytest

from optray.contracts.engine_api import S_CLAMPED_WARNING, SectionResult, SessionPanel, SPanel
from optray.contracts.optics_types import Frame
from optray.engine.mock import MockSession
from optray.gui.profile_view import ProfileView, chief_cuts

_I4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def make_result(n: int = 32, generation: int = 1, s: float = 5.0, dx: float = 0.1, dy: float = 0.2) -> SectionResult:
    wave = np.arange(n * n, dtype=float).reshape(n, n)
    return SectionResult(
        s_mm=s, generation=generation, wave=wave, ideal=wave * 2.0,
        medium_mask=np.zeros((n, n), bool), dx_mm=dx, dy_mm=dy, frame=Frame(_I4),
        radius_wave_mm=(1.0, 2.0), radius_ideal_mm=(1.1, 2.1), is_preview=False,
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
    assert calls == [target]
    assert view.current_s == pytest.approx(target)
    assert view.result().s_mm == pytest.approx(target)


def test_set_current_s_clamps_to_s_range(view, session):
    view.set_session(session)
    lo, hi = session.s_range()
    view.set_current_s(hi + 100.0)
    assert view.current_s == pytest.approx(hi)
    view.set_current_s(lo - 100.0)
    assert view.current_s == pytest.approx(lo)


def test_profile_changes_with_s(view, session):
    view.set_session(session)
    lo, hi = session.s_range()
    view.set_current_s(lo)
    a = view.curves("x")[0][1].copy()
    view.set_current_s(hi)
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
