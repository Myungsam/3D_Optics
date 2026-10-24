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
import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource

pytestmark = [pytest.mark.ac("AC-7")]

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


# --- (1b) independent 2-D vector-Snell oracle of the meridional fan --------------------------------

SINGLETS = ["LA1131", "AL100200G"]  # plano-convex singlets, N-BK7, infinite object, front surface = stop
FAN_FILL = 0.8  # fan radius / entrance-pupil radius of the side view (documented in side_view_real.FAN_FILL)
TOL_ORACLE_MM = 1e-6  # observed worst 1.2e-7 mm (fixture vs provider Sellmeier, finite-difference normal); a wrong tracer is off by >= 1e-3


def _fixture_text(name: str) -> str:
    raw = (_TESTS / "data" / "zmx" / f"{name}.zmx").read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("ascii", "replace")
    return text.replace("\r\n", "\n")


def _primary_index(text: str) -> str:
    return re.search(r"^PWAV (\d+)", text, re.M).group(1)


def _fixture_lens(name: str) -> dict:
    """Front surface (CURV, CONI, even-asphere PARM), thickness, back gap and ENPD, read from the fixture text."""
    text = _fixture_text(name)
    blocks = {int(m.group(1)): m.group(2) for m in re.finditer(r"SURF (\d+)\n(.*?)(?=\nSURF |\nBLNK)", text, re.S)}

    def num(surf: int, key: str, default: float = 0.0) -> float:
        m = re.search(rf"^\s*{key} (\S+)", blocks[surf], re.M)
        return float(m.group(1)) if m else default

    parm = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^\s*PARM (\d+) (\S+)", blocks[1], re.M)}
    return {
        "curv": num(1, "CURV"),
        "conic": num(1, "CONI"),
        "parm": parm,
        "thickness": num(1, "DISZ"),
        "back": num(2, "DISZ"),
        "enpd": float(re.search(r"^ENPD (\S+)", text, re.M).group(1)),
        "wl": float(re.search(rf"^WAVM {_primary_index(text)} (\S+)", text, re.M).group(1)),
    }


def _nbk7(wl_um: float) -> float:
    records = json.loads((_TESTS / "data" / "glass_fixture.json").read_text(encoding="utf-8"))
    c = next(r["record"]["coefficients"] for r in records if r["record"]["name"] == "N-BK7")
    lam2 = wl_um * wl_um
    return math.sqrt(1.0 + c[0] + sum(c[i] * lam2 / (lam2 - c[i + 1]) for i in range(1, len(c) - 1, 2)))


def _front_sag(g: dict, y: float) -> float:
    r2 = y * y
    z = g["curv"] * r2 / (1.0 + math.sqrt(1.0 - (1.0 + g["conic"]) * g["curv"] ** 2 * r2))
    return z + sum(coef * r2**i for i, coef in g["parm"].items() if 1 <= i <= 8)


def _snell2(d, normal, n1, n2):
    cos_i = -(d[0] * normal[0] + d[1] * normal[1])
    r = n1 / n2
    a = r * cos_i - math.sqrt(1.0 - r * r * (1.0 - cos_i * cos_i))
    return (r * d[0] + a * normal[0], r * d[1] + a * normal[1])


def _oracle_ray(g: dict, y0: float, z0: float) -> list[tuple[float, float]]:
    """(y, z) hits on the front surface, the plane back face and the image plane for a ray parallel to the axis."""
    n = _nbk7(g["wl"])
    d = (0.0, 1.0)  # (dy, dz)
    lo, hi = 0.0, 1.0e3  # parameter along the ray; the front surface is the first sag crossing
    y, z = y0, z0

    def f(t: float) -> float:
        return (z + t * d[1]) - _front_sag(g, y + t * d[0])

    for _ in range(200):  # bisection on the sign change of z - sag(y)
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0.0 else (lo, mid)
    t = 0.5 * (lo + hi)
    q1 = (y + t * d[0], z + t * d[1])
    eps = 1e-6
    slope = (_front_sag(g, q1[0] + eps) - _front_sag(g, q1[0] - eps)) / (2.0 * eps)
    nrm = (slope, -1.0)
    norm = math.hypot(*nrm)
    nrm = (nrm[0] / norm, nrm[1] / norm)  # points toward -z: against the incoming ray
    d2 = _snell2(d, nrm, 1.0, n)
    z_back = g["thickness"]
    t = (z_back - q1[1]) / d2[1]
    q2 = (q1[0] + t * d2[0], z_back)
    d3 = _snell2(d2, (0.0, -1.0), n, 1.0)
    z_img = z_back + g["back"]
    t = (z_img - z_back) / d3[1]
    q3 = (q2[0] + t * d3[0], z_img)
    return [q1, q2, q3]


@pytest.mark.parametrize("name", SINGLETS)
def test_meridional_fan_matches_independent_2d_snell_trace_and_is_all_valid(name):
    sess, system = _session(name)
    n_rays = 11
    sv = sess.side_view(n_rays=n_rays, fan="meridional")
    g = _fixture_lens(name)
    assert sv.ray_valid.all(), "every ray of the stop-filling fan passes the singlet"
    radius = FAN_FILL * g["enpd"] / 2.0
    for r, y_start in enumerate(np.linspace(-1.0, 1.0, n_rays) * radius):
        assert abs(sv.ray_paths[r, 0, 1] - y_start) <= TOL_ORACLE_MM  # fan heights
        assert abs(sv.ray_paths[r, 0, 0]) <= TOL_ORACLE_MM  # meridional: x = 0
        for k, (qy, qz) in enumerate(_oracle_ray(g, float(sv.ray_paths[r, 0, 1]), float(sv.ray_paths[r, 0, 2])), 1):
            assert abs(sv.ray_paths[r, k, 1] - qy) <= TOL_ORACLE_MM, (r, k)
            assert abs(sv.ray_paths[r, k, 2] - qz) <= TOL_ORACLE_MM, (r, k)
    chief = n_rays // 2
    assert np.abs(sv.ray_paths[chief, :, :2]).max() <= TOL_ORACLE_MM  # the on-axis ray stays on the axis
    assert (np.diff(sv.ray_sh[:, :, 0], axis=1) > 0.0).all()  # display s increases along every ray
    outer = sv.ray_paths[0, 2, 1]  # height on the back face
    assert outer * sv.ray_paths[0, 0, 1] > 0.0 and abs(outer) < abs(sv.ray_paths[0, 0, 1])  # refracted toward the axis


# --- (1c) input validation -----------------------------------------------------------------------


def test_even_meridional_n_rays_is_rejected():
    sess, _ = _session("LA1131")
    with pytest.raises(ValueError, match="odd n_rays"):
        sess.side_view(n_rays=10)


def test_unknown_fan_is_rejected():
    sess, _ = _session("LA1131")
    with pytest.raises(ValueError, match="fan"):
        sess.side_view(n_rays=11, fan="spiral")


def test_ninety_degree_field_is_a_value_error_not_nan():
    sess, _ = _session("LA1131")
    with pytest.raises(ValueError):
        sess.side_view(n_rays=3, fields=((0.0, 90.0),))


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


def _origins_of(name):
    sess, _ = _session(name)
    return [_origin(f) for f in sess.side_view().vertex_frames]


def test_vertex_frames_absolute_mirror_fold():
    """Hand-computed origins, independent of ``surface_frames``: SURF 1 at 0, the fold (45 deg tilt, DISZ 50)
    at z = 50, and the image 40 mm along +y from it after the mirror (Zemax: y' = z' x x')."""
    o = _origins_of("mirror_fold")
    expected = [(0.0, 0.0, 0.0), (0.0, 0.0, 50.0), (0.0, 0.0, 50.0), (0.0, 0.0, 50.0), (0.0, 40.0, 50.0)]
    assert len(o) == 6
    for k, e in enumerate(expected, start=1):
        assert np.max(np.abs(o[k] - e)) <= TOL_FRAME, (k, o[k], e)


def test_vertex_frames_absolute_tilted_plate():
    """plate_coordbrk20: a 20 deg x-tilt, a 10 mm plate along the tilted axis, then the tilt is undone and
    SURF 5 sits 20 mm further along global z. Right-handed rotation about +x maps z to (0, -sin, cos)."""
    t = np.radians(20.0)
    o = _origins_of("plate_coordbrk20")
    expected = {
        1: (0.0, 0.0, 0.0),
        2: (0.0, 0.0, 0.0),
        3: (0.0, -10.0 * np.sin(t), 10.0 * np.cos(t)),
        4: (0.0, -10.0 * np.sin(t), 10.0 * np.cos(t)),
        5: (0.0, -10.0 * np.sin(t), 10.0 * np.cos(t) + 20.0),
    }
    for k, e in expected.items():
        assert np.max(np.abs(o[k] - e)) <= TOL_FRAME, (k, o[k], e)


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


# --- rendering (W6, offscreen): the drawn SURF 1 outline ------------------------------------------


def _grab_gray(widget) -> np.ndarray:
    from PySide6 import QtGui

    img = widget.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w]
    return buf[..., :3].astype(float).sum(axis=2)


def test_rendered_surf1_outline_matches_view_transform_within_one_pixel():
    """Render with and without the SURF 1 outline item; the pixels that differ ARE the drawn SURF 1. For every
    pixel row of the curve, its measured column must be the view transform of the outline's (s, h) data."""
    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sess, _ = _session("LA1131")
    panel = _resolve("gui.side_view")(parent=None)
    panel.resize(900, 520)
    panel.show()
    panel.set_session(sess)
    sv = sess.side_view()
    panel.set_current_s(sv.s_range[1])  # park the z cursor away from SURF 1
    app.processEvents()

    vb = panel.getPlotItem().vb
    pts = sv.outlines[1].points_sh
    # the outline items are the only curves with one point per outline sample, added in surface order; they are
    # found by position, not by their data, so a wrongly drawn curve is still the one measured
    curves = [it for it in vb.addedItems if isinstance(it, pg.PlotCurveItem) and len(it.getData()[0]) == len(pts)]
    assert len(curves) == len(sv.outlines)
    item = curves[1]
    _grab_gray(panel)  # the first paint is still settling (grid, ticks); compare two settled renders
    app.processEvents()
    with_curve = _grab_gray(panel)
    assert np.array_equal(with_curve, _grab_gray(panel)), "render is not stable between two grabs"
    x0, x1 = vb.viewRange()[0]
    y0, y1 = vb.viewRange()[1]
    rect = vb.sceneBoundingRect()

    def to_px(s: float, h: float) -> tuple[float, float]:
        sx = rect.left() + (s - x0) / (x1 - x0) * rect.width()
        sy = rect.top() + (y1 - h) / (y1 - y0) * rect.height()
        p = panel.viewportTransform().map(QtCore.QPointF(sx, sy))  # exact (mapFromScene rounds to int pixels)
        return p.x(), p.y()

    item.setVisible(False)
    app.processEvents()
    without_curve = _grab_gray(panel)
    delta = np.abs(with_curve - without_curve)
    diff = delta > 1.0
    assert diff.any(), "hiding the SURF 1 outline item changed nothing: it is not what is drawn"

    px = np.array([to_px(s, h) for s, h in pts])
    errs = []
    for row in range(int(np.ceil(px[:, 1].min())) + 1, int(np.floor(px[:, 1].max()))):
        cols = np.flatnonzero(diff[row])
        if cols.size == 0:
            continue
        # expected column of the polyline on this pixel row (interpolated along the sampled outline)
        order = np.argsort(px[:, 1])
        expected = float(np.interp(row + 0.5, px[order, 1], px[order, 0]))
        below = float(np.interp(row + 1.5, px[order, 1], px[order, 0]))
        if abs(below - expected) > 1.0:  # near-horizontal stretch of the curve: its column is ill-defined per row
            continue
        near = cols[np.abs(cols - expected) <= 4]
        if near.size:  # ink-weighted centroid of the pixels the outline added; pixel column c is centred at c + 0.5
            centroid = float(np.average(near, weights=delta[row, near])) + 0.5
            errs.append(abs(centroid - expected))
    assert len(errs) >= 20, f"only {len(errs)} measurable rows of the drawn SURF 1"
    assert max(errs) <= TOL_PX, f"drawn SURF 1 is off its (s, h) data by {max(errs):.2f} px"
    panel.close()
