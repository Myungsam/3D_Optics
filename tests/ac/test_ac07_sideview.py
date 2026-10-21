"""AC-7 side view: plotted geometry equals true geometry (plan L783, spec L87).

Data part (W1 gate I3), run against the real session resolved through ENTRYPOINTS:
  (1) ray vertices lie on the surface sag (<= tol_vertex_on_sag_mm) and glass segments are drawn;
  (2) vertex frames equal ``surface_frames()`` origins (<= tol_frame_origin_mm) incl. folded systems;
      the display coordinate s is the unfolded |DISZ| accumulation (D19).
Rendering part (W6, offscreen): SURF 1 vertex pixel within tol_render_surf1_px.

Layout assumed from the SideViewData contract: ``vertex_frames[k]`` and ``outlines[k]`` belong to
``system.surfaces[k]``; ``ray_paths[:, 0]`` is the source plane and ``ray_paths[:, k]`` (k >= 1) the
hit on surface k, so ``ray_paths.shape[1] == len(system.surfaces)``.

Constants: tests/data/ac_constants.toml [ac07]. The sag oracle below is independent of the code under test.
"""
from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource

pytestmark = [pytest.mark.ac("AC-7"), pytest.mark.wip]

_TESTS = Path(__file__).resolve().parents[1]
with open(_TESTS / "data" / "ac_constants.toml", "rb") as _fh:
    C = tomllib.load(_fh)["ac07"]

TOL_SAG = C["tol_vertex_on_sag_mm"]  # [ac07].tol_vertex_on_sag_mm
TOL_FRAME = C["tol_frame_origin_mm"]  # [ac07].tol_frame_origin_mm
TOL_PX = C["tol_render_surf1_px"]  # [ac07].tol_render_surf1_px
FOLDED = [n.removesuffix(".zmx") for n in C["folded_systems"]]  # [ac07].folded_systems
SAG_SYSTEMS = ["LA1131", "AL100200G", *FOLDED]  # spherical, even asphere, OAP + SCBD/COORDBRK, flat fold


def _resolve(key: str):
    mod, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(mod), attr)


def _session(name: str):
    res = _resolve("load_zmx")(_TESTS / "data" / "zmx" / f"{name}.zmx")
    assert res.ok, res.message
    system = res.system
    sess = _resolve("session")()
    sess.set_system(system)
    sess.set_source(
        LaserSource(
            wl_um=system.wavelengths_um[system.primary_wl_index],
            w0_mm=(0.5, 0.5),
            waist_s_mm=-20.0,
            m2=(1.0, 1.0),
        )
    )
    return sess, system


def _sag(surface, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Independent sag oracle (conic + even asphere terms; planes for COORDBRK/PARAXIAL)."""
    if surface.kind in ("COORDBRK", "PARAXIAL"):
        return np.zeros_like(x)
    assert surface.kind in ("STANDARD", "EVENASPH"), f"oracle has no sag for {surface.kind}"
    r2 = x * x + y * y
    c = surface.curv
    z = c * r2 / (1.0 + np.sqrt(1.0 - (1.0 + surface.conic) * c * c * r2))
    if surface.kind == "EVENASPH":
        for i, coef in surface.parm:
            if 1 <= i <= 8:  # PARM 0 and PARM > 8 are not even-asphere terms
                z = z + coef * r2**i  # PARM i multiplies r^(2i)
    return z


def _to_local(frame, p: np.ndarray) -> np.ndarray:
    m = np.asarray(frame.matrix, dtype=float)
    return (p - m[:3, 3]) @ m[:3, :3]  # rotation is orthonormal: R^T (p - o)


def _origin(frame) -> np.ndarray:
    return np.asarray(frame.matrix, dtype=float)[:3, 3]


def _inside(poly: np.ndarray, pt: np.ndarray) -> bool:
    """Even-odd ray casting of ``pt`` (s, h) against the closed polygon ``poly`` (M, 2)."""
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    cross = ((ys > y) != (yj > y)) & (x < (xj - xs) * (y - ys) / np.where(yj == ys, 1.0, yj - ys) + xs)
    return bool(np.count_nonzero(cross) % 2)


def _chief(sv) -> int:
    """Row of the on-axis ray in a one-ray, one-field side view."""
    assert sv.ray_paths.shape[0] == 1 and bool(sv.ray_valid[0])
    return 0


# --- (1) vertices on the sag, glass interior drawn ---------------------------------------------


@pytest.mark.parametrize("fan", ["meridional", "full"])
@pytest.mark.parametrize("name", SAG_SYSTEMS)
def test_ray_vertices_lie_on_surface_sag(name, fan):
    sess, system = _session(name)
    sv = sess.side_view(n_rays=11, fan=fan)
    assert sv.ray_paths.shape[1] == len(system.surfaces)
    valid = np.flatnonzero(sv.ray_valid)
    assert valid.size > 0
    frames = sv.vertex_frames
    worst = 0.0
    for k in range(1, len(system.surfaces)):
        loc = np.array([_to_local(frames[k], sv.ray_paths[r, k]) for r in valid])
        worst = max(worst, float(np.max(np.abs(loc[:, 2] - _sag(system.surfaces[k], loc[:, 0], loc[:, 1])))))
    assert worst <= TOL_SAG


@pytest.mark.parametrize("name", SAG_SYSTEMS)
def test_outline_points_lie_on_surface_sag(name):
    sess, system = _session(name)
    sv = sess.side_view()
    for o in sv.outlines:
        loc = np.array([_to_local(sv.vertex_frames[o.index], p) for p in o.points])
        err = np.abs(loc[:, 2] - _sag(system.surfaces[o.index], loc[:, 0], loc[:, 1]))
        assert float(err.max()) <= TOL_SAG


def test_glass_interval_is_drawn_inside_element_polygon():
    sess, system = _session("LA1131")
    sv = sess.side_view(n_rays=11)
    glass_gaps = [
        k
        for k in range(1, len(system.surfaces) - 1)
        if sv.gap_media[k] is not None and not system.surfaces[k].is_mirror
    ]
    assert glass_gaps, "LA1131 has a glass gap after SURF 1"
    assert len(sv.element_polygons) >= 1
    for r in np.flatnonzero(sv.ray_valid):
        for k in glass_gaps:
            a, b = sv.ray_sh[r, k], sv.ray_sh[r, k + 1]
            assert np.isfinite(a).all() and np.isfinite(b).all()
            mid = 0.5 * (a + b)
            assert any(_inside(np.asarray(p, float), mid) for p in sv.element_polygons)


def test_ray_paths_are_continuous_for_valid_rays():
    sess, _ = _session("LA1131")
    sv = sess.side_view(n_rays=11)
    assert np.isfinite(sv.ray_paths[sv.ray_valid]).all()
    assert np.isfinite(sv.ray_sh[sv.ray_valid]).all()


@pytest.mark.parametrize("plane,col", [("yz", 1), ("xz", 0)])
def test_unfolded_system_display_coordinates_equal_global_coordinates(plane, col):
    sess, _ = _session("LA1131")
    sv = sess.side_view(n_rays=11, plane=plane)
    v = sv.ray_valid
    assert np.max(np.abs(sv.ray_sh[v, :, 0] - sv.ray_paths[v, :, 2])) <= TOL_SAG
    assert np.max(np.abs(sv.ray_sh[v, :, 1] - sv.ray_paths[v, :, col])) <= TOL_SAG


# --- (2) frames and unfolded s ------------------------------------------------------------------


@pytest.mark.parametrize("name", SAG_SYSTEMS)
def test_vertex_frames_origin_matches_surface_frames(name):
    sess, system = _session(name)
    sv = sess.side_view()
    ref = _resolve("surface_frames")(system)
    assert len(sv.vertex_frames) == len(ref) == len(system.surfaces)
    for fa, fb in zip(sv.vertex_frames, ref, strict=True):
        oa, ob = _origin(fa), _origin(fb)
        finite = np.isfinite(oa) & np.isfinite(ob)
        assert np.array_equal(oa[~finite], ob[~finite])  # infinite object: non-finite components must be equal
        assert np.max(np.abs(oa[finite] - ob[finite]), initial=0.0) <= TOL_FRAME


@pytest.mark.parametrize("name", SAG_SYSTEMS)
def test_outline_axis_sample_sits_at_frame_origin(name):
    sess, _ = _session(name)
    sv = sess.side_view()
    for o in sv.outlines:
        mid = o.points[len(o.points) // 2]  # OUTLINE_SAMPLES is odd: the middle sample is the vertex
        assert np.max(np.abs(mid - _origin(sv.vertex_frames[o.index]))) <= TOL_FRAME


@pytest.mark.parametrize("name", SAG_SYSTEMS)
def test_vertex_s_is_cumulative_abs_disz_from_surf1(name):
    sess, system = _session(name)
    sv = sess.side_view()
    s = sv.vertex_s_mm
    assert len(s) == len(system.surfaces)
    t = system.surfaces[0].thickness
    assert s[0] == -t if math.isinf(t) else abs(s[0] + t) <= TOL_FRAME
    acc = 0.0
    for k in range(1, len(system.surfaces)):
        assert abs(s[k] - acc) <= TOL_FRAME
        acc += abs(system.surfaces[k].thickness)


@pytest.mark.parametrize("name", FOLDED)
def test_folded_system_global_chief_path_turns(name):
    sess, _ = _session(name)
    sv = sess.side_view(n_rays=1)
    p = sv.ray_paths[_chief(sv)]
    seg = np.diff(p, axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-9]
    cosang = float(seg[0] @ seg[-1] / (np.linalg.norm(seg[0]) * np.linalg.norm(seg[-1])))
    assert math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) > 1.0


@pytest.mark.parametrize("name", FOLDED)
def test_folded_system_display_s_ends_at_unfolded_last_vertex(name):
    sess, _ = _session(name)
    sv = sess.side_view(n_rays=1)
    r = _chief(sv)
    assert abs(sv.ray_sh[r, -1, 0] - sv.vertex_s_mm[-1]) <= TOL_FRAME + TOL_SAG
    assert abs(sv.ray_sh[r, -1, 1]) <= TOL_SAG  # chief ray stays on the unfolded axis


def test_mirror_fold_chief_ray_display_s_equals_abs_disz_accumulation():
    sess, system = _session("mirror_fold")
    sv = sess.side_view(n_rays=1)
    r = _chief(sv)
    for k in range(1, len(system.surfaces)):
        assert abs(sv.ray_sh[r, k, 0] - sv.vertex_s_mm[k]) <= TOL_SAG
        assert abs(sv.ray_sh[r, k, 1]) <= TOL_SAG


def test_mirror_fold_global_leg_after_mirror_is_perpendicular_with_disz_length():
    sess, system = _session("mirror_fold")
    sv = sess.side_view(n_rays=1)
    p = sv.ray_paths[_chief(sv)]
    leg_in = p[2] - p[1]  # SURF 1 -> fold mirror (COORDBRK SURF 2 is coincident with the mirror)
    leg_out = p[5] - p[4]  # second COORDBRK (at the mirror) -> SURF 5 after its DISZ = -40
    assert abs(np.linalg.norm(leg_out) - abs(system.surfaces[4].thickness)) <= TOL_SAG
    assert abs(float(leg_in @ leg_out)) <= TOL_SAG * np.linalg.norm(leg_in) * np.linalg.norm(leg_out)
    # absolute geometry: the fold mirror vertex is (0, 0, 50) and the image is 40 mm along +y from it
    assert np.max(np.abs(p[1] - (0.0, 0.0, 0.0))) <= TOL_SAG
    assert np.max(np.abs(p[2] - (0.0, 0.0, 50.0))) <= TOL_SAG
    assert np.max(np.abs(p[5] - (0.0, 40.0, 50.0))) <= TOL_SAG


# --- rendering (W6, offscreen): SURF 1 vertex pixel -----------------------------------------------


def _grab_gray(widget) -> np.ndarray:
    from PySide6 import QtGui

    img = widget.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w]
    return buf[..., :3].astype(float).sum(axis=2)


def test_rendered_surf1_vertex_pixel_matches_view_transform_within_one_pixel():
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sess, _ = _session("LA1131")
    panel = _resolve("gui.side_view")(parent=None)
    panel.resize(900, 520)
    panel.show()
    panel.set_session(sess)
    app.processEvents()

    sv = sess.side_view()
    s1, s_end = sv.vertex_s_mm[1], sv.s_range[1]
    vb = panel.getPlotItem().vb
    x0, x1 = vb.viewRange()[0]
    rect = vb.sceneBoundingRect()

    def expected_px(s: float) -> float:
        scene_x = rect.left() + (s - x0) / (x1 - x0) * rect.width()
        return panel.mapFromScene(QtCore.QPointF(scene_x, rect.center().y())).x()

    # The z cursor is a 2 px line drawn at s; find its pixel column by differencing two renders.
    panel.set_current_s(s1)
    app.processEvents()
    at_s1 = _grab_gray(panel)
    panel.set_current_s(s_end)
    app.processEvents()
    at_end = _grab_gray(panel)
    cols = np.flatnonzero((np.abs(at_s1 - at_end) > 1.0).any(axis=0))
    assert cols.size > 0
    groups = np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1)
    centers = [float(g.mean()) for g in groups]
    measured = min(centers, key=lambda c: abs(c - expected_px(s1)))
    assert abs(measured - expected_px(s1)) <= TOL_PX
    panel.close()
