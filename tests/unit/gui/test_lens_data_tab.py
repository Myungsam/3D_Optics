"""LensDataTab tests (pytest-qt, offscreen). Data from MockSession and contract v1 dataclasses."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from PySide6 import QtCore

from optray.contracts.engine_api import LensDataRow, LensDataView, SessionPanel
from optray.engine.mock import MockSession
from optray.gui.tabs.lens_data_tab import LensDataTab, fmt


class _NoLensSession(MockSession):
    @property
    def system(self):  # type: ignore[override]
        return None


def _col(table, col):
    return [table.item(r, col).text() for r in range(table.rowCount())]


@pytest.fixture
def tab(qtbot):
    w = LensDataTab()
    qtbot.addWidget(w)
    w.resize(900, 700)
    return w


@pytest.fixture
def session():
    s = MockSession(step_s=0)
    yield s
    s.close()


def test_is_session_panel_and_constructible_without_parent(tab):
    assert isinstance(tab, SessionPanel)
    assert tab.view is None
    assert tab.surfaces.rowCount() == 0
    assert tab._status.text() == "No lens loaded"


def test_fmt():
    assert fmt(math.inf) == "∞"
    assert fmt(-math.inf) == "−∞"
    assert fmt(None) == "—"
    assert fmt(1.5) == "1.5"
    assert fmt(math.nan) == "nan"


def test_surface_table_matches_view(tab, session):
    tab.set_session(session)
    view = session.lens_data()
    t = tab.surfaces
    assert t.rowCount() == len(view.rows)
    assert _col(t, 0) == [str(r.index) for r in view.rows]
    assert _col(t, 1) == [r.kind for r in view.rows]
    assert t.item(0, 2).text() == "∞"  # object plane, flat
    assert t.item(1, 2).text() == fmt(view.rows[1].radius_mm)
    assert t.item(1, 4).text() == view.rows[1].glass
    assert t.item(0, 4).text() == "—"  # no glass
    assert t.item(0, 6).text() == "—"  # no index
    assert _col(t, 9) == ["STOP" if r.is_stop else "" for r in view.rows]
    assert t.item(1, 5).text() == "exact"


def test_paraxial_summary_both_axes(tab, session):
    tab.set_session(session)
    p = session.paraxial()
    t = tab.cardinals
    assert t.rowCount() == 2
    assert _col(t, 0) == ["x", "y"]
    assert t.item(1, 1).text() == fmt(p.cardinal_y.efl_mm)
    assert t.item(0, 5).text() == fmt(p.cardinal_x.hp_s_mm)
    assert fmt(p.magnification) in tab._summary.text()
    assert fmt(p.wl_um) in tab._summary.text()


def test_matrices_show_e1_with_determinant(tab, session):
    tab.set_session(session)
    view = session.lens_data()
    t = tab.matrices
    assert t.rowCount() == len(view.element_matrices_e1)
    for i, (label, m) in enumerate(view.element_matrices_e1):
        assert t.item(i, 0).text() == label
        assert t.item(i, 1).text() == fmt(m[0][0])
        assert t.item(i, 4).text() == fmt(m[1][1])
        det = float(np.linalg.det(m))
        assert float(t.item(i, 5).text()) == pytest.approx(det, rel=1e-5)


def test_e1_refraction_determinant_is_n_ratio(tab):
    """Mondal refraction [[1,0],[-Δn/(n'R), n/n']] has det n/n' (not 1); the tab must show it."""
    n, n2, R = 1.0, 1.5, 50.0
    m = np.array([[1.0, 0.0], [-(n2 - n) / (n2 * R), n / n2]])
    base = MockSession(step_s=0).lens_data()
    tab.set_view(replace(base, element_matrices_e1=(("S1", m),)))
    assert float(tab.matrices.item(0, 5).text()) == pytest.approx(n / n2, rel=1e-5)


def test_warnings_and_proxy_badge(tab):
    base = MockSession(step_s=0).lens_data()
    rows = list(base.rows)
    rows[1] = replace(rows[1], match_type="proxy")
    rows[2] = replace(rows[2], match_type="missing", glass="XYZ", n_primary=None)
    tab.set_view(LensDataView(tuple(rows), base.paraxial, base.element_matrices_e1, warnings=("w1", "w2")))
    assert tab.surfaces.item(1, 5).text() == "proxy !"
    assert tab.surfaces.item(1, 5).font().bold()
    assert tab.surfaces.item(2, 5).text() == "missing !!"
    assert tab.surfaces.item(2, 6).text() == "—"
    assert not tab._warnings.isHidden()
    assert "w1" in tab._warnings.text() and "w2" in tab._warnings.text()


def test_warnings_hidden_when_none(tab):
    base = MockSession(step_s=0).lens_data()
    tab.set_view(replace(base, warnings=()))
    assert tab._warnings.isHidden()


def test_mirror_row_has_no_match_badge(tab):
    base = MockSession(step_s=0).lens_data()
    mirror = LensDataRow(1, "STANDARD", -100.0, -20.0, "MIRROR", None, None, 5.0, 0.0, True)
    tab.set_view(replace(base, rows=(mirror,)))
    assert tab.surfaces.item(0, 5).text() == "—"
    assert tab.surfaces.item(0, 9).text() == "STOP"


def test_no_lens_session_clears(tab, session):
    tab.set_session(session)
    assert tab.surfaces.rowCount() > 0
    tab.set_session(_NoLensSession(step_s=0))
    assert tab.view is None
    assert tab.surfaces.rowCount() == tab.cardinals.rowCount() == tab.matrices.rowCount() == 0
    assert tab._status.text() == "No lens loaded"


def test_refresh_follows_session_changes(tab, session):
    tab.set_session(session)
    before = tab.surfaces.item(0, 3).text()
    session.set_object_distance(250.0)
    tab.refresh()
    assert tab.surfaces.item(0, 3).text() == "250"
    assert tab.surfaces.item(0, 3).text() != before


def test_replacing_session_refills(tab):
    a, b = MockSession(step_s=0), MockSession(step_s=0)
    b.set_object_distance(123.0)
    tab.set_session(a)
    tab.set_session(b)
    assert tab.surfaces.item(0, 3).text() == "123"
    a.close()
    b.close()


def test_read_only_tables(tab, session):
    tab.set_session(session)
    for t in (tab.surfaces, tab.cardinals, tab.matrices):
        assert not t.item(0, 0).flags() & QtCore.Qt.ItemFlag.ItemIsEditable


# -- W6 gui-lens-data: range badge, summary row, rejection text, cheap refresh ------------------


def test_range_badge_when_index_undefined_at_active_wavelength(tab):
    base = MockSession(step_s=0).lens_data()
    rows = list(base.rows)
    rows[1] = replace(rows[1], glass="BD-2", match_type="exact", n_primary=None)
    tab.set_view(replace(base, rows=tuple(rows)))
    item = tab.surfaces.item(1, 5)
    assert item.text() == "range !"
    assert item.font().bold()
    assert "wavelength" in item.toolTip()


def test_badge_texts_and_tooltips(tab):
    base = MockSession(step_s=0).lens_data()
    rows = [replace(base.rows[1], match_type=m) for m in ("exact", "alias", "proxy", "model")]
    tab.set_view(replace(base, rows=tuple(rows)))
    assert _col(tab.surfaces, 5) == ["exact", "alias", "proxy !", "model !"]
    assert [tab.surfaces.item(i, 5).font().bold() for i in range(4)] == [False, False, True, True]
    assert "Proxy" in tab.surfaces.item(2, 5).toolTip()


def test_summary_row_has_efl_bfl_h_hp_at_active_wavelength(tab, session):
    tab.set_session(session)
    p = session.lens_data().paraxial
    text = tab._summary.text()
    for label, v in (("EFL", p.cardinal_y.efl_mm), ("BFL", p.cardinal_y.bfl_mm), ("H =", p.cardinal_y.h_s_mm),
                     ("H′ =", p.cardinal_y.hp_s_mm)):  # fmt: skip
        assert f"{label} {'= ' if label in ('EFL', 'BFL') else ''}{fmt(v)}" in text
    assert f"λ = {fmt(p.wl_um)}" in text


def _rejected():
    from optray.contracts.zmx_types import LoadResult, RejectReason

    return LoadResult(False, None, "미지원: MODE NSC", reason=RejectReason.MODE_NSC)


def test_rejection_reason_text_keeps_previous_lens(tab, session):
    tab.set_session(session)
    rows = tab.surfaces.rowCount()
    assert tab._rejection.isHidden()
    tab.show_load_result(_rejected())
    assert not tab._rejection.isHidden()
    assert "MODE_NSC" in tab._rejection.text() or "mode_nsc" in tab._rejection.text().lower()
    assert "미지원: MODE NSC" in tab._rejection.text()
    assert tab.surfaces.rowCount() == rows


def test_successful_load_clears_rejection_and_refreshes(tab, session):
    from optray.contracts.zmx_types import LoadResult

    tab.set_session(session)
    tab.show_load_result(_rejected())
    session.set_object_distance(321.0)
    tab.show_load_result(LoadResult(True, session.system, "ok"))
    assert tab._rejection.isHidden()
    assert tab.surfaces.item(0, 3).text() == "321"


def test_set_session_clears_stale_rejection(tab, session):
    tab.show_load_result(_rejected())
    tab.set_session(session)
    assert tab._rejection.isHidden()


class _Counting(MockSession):
    calls = 0

    def lens_data(self):
        type(self).calls += 1
        return super().lens_data()


def test_refresh_is_idempotent_and_skips_unchanged_state(tab):
    s = _Counting(step_s=0)
    _Counting.calls = 0
    tab.set_session(s)
    first = tab.view
    assert _Counting.calls == 1
    for _ in range(5):
        tab.refresh()
    assert _Counting.calls == 1
    assert tab.view is first
    s.set_object_distance(77.0)
    tab.refresh()
    tab.refresh()
    assert _Counting.calls == 2
    assert tab.surfaces.item(0, 3).text() == "77"
    tab.refresh(force=True)
    assert _Counting.calls == 3
    s.close()


def test_direct_set_view_does_not_pin_the_refresh_key(tab, session):
    tab.set_session(session)
    base = session.lens_data()
    tab.set_view(replace(base, rows=base.rows[:1]))
    assert tab.surfaces.rowCount() == 1
    tab.refresh()
    assert tab.surfaces.rowCount() == len(base.rows)
