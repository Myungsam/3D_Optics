"""SideView widget tests (pytest-qt, offscreen). Data built from contract dataclasses only."""
from __future__ import annotations

import time

import numpy as np
import pytest

from optray.contracts.engine_api import SideViewData, SurfaceOutline
from optray.contracts.optics_types import Frame
from optray.gui.side_view import SideView


def _frame(z: float) -> Frame:
    return Frame(((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, z), (0.0, 0.0, 0.0, 1.0)))


def make_data(n_surf: int = 2, n_rays: int = 11, pitch: float = 10.0) -> SideViewData:
    zs = [pitch * i for i in range(n_surf)]
    y = np.linspace(-5, 5, 41)
    outlines = tuple(
        SurfaceOutline(i, np.stack([np.zeros_like(y), y, z + 0.02 * y**2 * (-1) ** i], axis=1)) for i, z in enumerate(zs)
    )
    y0 = np.linspace(-4, 4, n_rays)
    zcol = np.array([-5.0] + zs)
    paths = np.zeros((n_rays, n_surf + 1, 3))
    for j in range(n_surf + 1):
        paths[:, j, 2] = zcol[j]
        paths[:, j, 1] = y0 * (1 - 0.05 * j)
    return SideViewData(outlines, tuple(_frame(z) for z in zs), tuple(zs), paths,
                        np.ones(n_rays, bool), (0.0, zs[-1]))


@pytest.fixture
def view(qtbot):
    v = SideView()
    qtbot.addWidget(v)
    v.resize(800, 500)
    return v


def test_axis_labels(view):
    assert view.getAxis("bottom").labelText == "z (mm)"
    assert view.getAxis("left").labelText == "y (mm)"


def test_item_counts(view):
    view.set_data(make_data(), glass_gaps=(True,))
    c = view.item_counts()
    assert c == dict(outlines=2, ray_batch=1, envelope=2, fills=2)


def test_cursor_signal_and_clamp(view, qtbot):
    view.set_data(make_data())
    with qtbot.waitSignal(view.cursorMoved, timeout=1000) as sig:
        view._cursor.setValue(4.0)  # same call a mouse drag makes
    assert sig.args[0] == pytest.approx(4.0, abs=1e-9)
    with qtbot.waitSignal(view.cursorMoved, timeout=1000) as sig:
        view._cursor.setValue(99.0)
    assert sig.args[0] == pytest.approx(10.0)
    assert view.cursor_s() == pytest.approx(10.0)
    assert view._cursor.value() == pytest.approx(10.0)
    view.set_cursor_s(3.0)
    assert view._cursor.value() == pytest.approx(3.0)


def test_cursor_unclamped(view, qtbot):
    view.set_data(make_data())
    view.set_clamp(False)
    with qtbot.waitSignal(view.cursorMoved) as sig:
        view._cursor.setValue(99.0)
    assert sig.args[0] == pytest.approx(99.0)


def test_redraw_timing(view):
    d = make_data(n_surf=10, n_rays=50)
    view.set_data(d)
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        view.set_data(d)
        view.grab()
        best = min(best, time.perf_counter() - t)
    assert best <= 0.030, f"redraw {best * 1e3:.1f} ms"


def test_empty_and_invalid(view):
    view.set_data(None)
    view.set_data(SideViewData((), (), (), np.zeros((0, 0, 3)), np.zeros(0, bool), (0.0, 1.0)))
    d = make_data()
    d.ray_valid[:] = False
    view.set_data(d)
    d2 = make_data()
    d2.ray_paths[3, 1:, :] = np.nan
    d2.ray_valid[3] = False
    view.set_data(d2)
    view.grab()
