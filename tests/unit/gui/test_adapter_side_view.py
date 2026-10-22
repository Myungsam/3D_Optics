"""gui/adapters/side_view_real: SideViewData from a LensSystem (AC-7 data part, D19).

The expectations mirror tests/ac/test_ac07_sideview.py (data part), run against the adapter directly:
no session is needed.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import OUTLINE_SAMPLES
from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource
from optray.geometry.frames import surface_frames
from optray.glass.catalog import default_glass_provider
from optray.gui.adapters.side_view_real import build_side_view
from optray.zmx.load import load_zmx

_DATA = Path(__file__).parents[2] / "data"
C = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac07"]
TOL_SAG = C["tol_vertex_on_sag_mm"]
TOL_FRAME = C["tol_frame_origin_mm"]
FOLDED = [n.removesuffix(".zmx") for n in C["folded_systems"]]
SYSTEMS = ["LA1131", "AL100200G", *FOLDED]

_GLASS = default_glass_provider()
_cache: dict[str, tuple] = {}


def _load(name: str):
    if name not in _cache:
        res = load_zmx(_DATA / "zmx" / f"{name}.zmx", glass=_GLASS)
        assert res.ok, res.message
        _cache[name] = (res.system, res.system.wavelengths_um[res.system.primary_wl_index])
    return _cache[name]


def _view(name: str, n_rays: int = 11, **kw):
    system, wl = _load(name)
    laser = LaserSource(wl_um=wl, w0_mm=(0.5, 0.5), waist_s_mm=-20.0, m2=(1.0, 1.0))
    return system, build_side_view(system, _GLASS, wl, n_rays, source=laser, **kw)


def _sag(surface, x, y):
    if surface.kind in ("COORDBRK", "PARAXIAL"):
        return np.zeros_like(x)
    assert surface.kind in ("STANDARD", "EVENASPH")
    r2 = x * x + y * y
    c = surface.curv
    z = c * r2 / (1.0 + np.sqrt(1.0 - (1.0 + surface.conic) * c * c * r2))
    if surface.kind == "EVENASPH":
        for i, coef in surface.parm:
            if 1 <= i <= 8:
                z = z + coef * r2**i
    return z


def _local(frame, p):
    m = np.asarray(frame.matrix, dtype=float)
    return (p - m[:3, 3]) @ m[:3, :3]


def _inside(poly, pt):
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    cross = ((ys > y) != (yj > y)) & (x < (xj - xs) * (y - ys) / np.where(yj == ys, 1.0, yj - ys) + xs)
    return bool(np.count_nonzero(cross) % 2)


@pytest.mark.parametrize("fan", ["meridional", "full"])
@pytest.mark.parametrize("name", SYSTEMS)
def test_ray_vertices_lie_on_surface_sag(name, fan):
    system, sv = _view(name, fan=fan)
    assert sv.ray_paths.shape == (11, len(system.surfaces), 3)
    valid = np.flatnonzero(sv.ray_valid)
    assert valid.size > 0
    worst = 0.0
    for k in range(1, len(system.surfaces)):
        loc = np.array([_local(sv.vertex_frames[k], sv.ray_paths[r, k]) for r in valid])
        worst = max(worst, float(np.max(np.abs(loc[:, 2] - _sag(system.surfaces[k], loc[:, 0], loc[:, 1])))))
    assert worst <= TOL_SAG


@pytest.mark.parametrize("name", SYSTEMS)
def test_outline_points_lie_on_surface_sag(name):
    system, sv = _view(name)
    assert sv.outlines
    for o in sv.outlines:
        assert o.points.shape == (OUTLINE_SAMPLES, 3)
        loc = np.array([_local(sv.vertex_frames[o.index], p) for p in o.points])
        assert float(np.abs(loc[:, 2] - _sag(system.surfaces[o.index], loc[:, 0], loc[:, 1])).max()) <= TOL_SAG
        mid = o.points[OUTLINE_SAMPLES // 2]
        assert np.max(np.abs(mid - np.asarray(sv.vertex_frames[o.index].matrix)[:3, 3])) <= TOL_FRAME


def test_glass_interval_is_drawn_inside_element_polygon():
    system, sv = _view("LA1131")
    gaps = [
        k
        for k in range(1, len(system.surfaces) - 1)
        if sv.gap_media[k] is not None and not system.surfaces[k].is_mirror
    ]
    assert gaps and len(sv.element_polygons) == len(gaps)
    for r in np.flatnonzero(sv.ray_valid):
        for k in gaps:
            mid = 0.5 * (sv.ray_sh[r, k] + sv.ray_sh[r, k + 1])
            assert any(_inside(p, mid) for p in sv.element_polygons)


@pytest.mark.parametrize("plane,col", [("yz", 1), ("xz", 0)])
def test_unfolded_display_coordinates_equal_global_coordinates(plane, col):
    _, sv = _view("LA1131", plane=plane)
    v = sv.ray_valid
    assert np.isfinite(sv.ray_sh[v]).all() and np.isfinite(sv.ray_paths[v]).all()
    assert np.max(np.abs(sv.ray_sh[v, :, 0] - sv.ray_paths[v, :, 2])) <= TOL_SAG
    assert np.max(np.abs(sv.ray_sh[v, :, 1] - sv.ray_paths[v, :, col])) <= TOL_SAG


@pytest.mark.parametrize("name", SYSTEMS)
def test_vertex_frames_match_surface_frames_and_s_is_abs_disz_accumulation(name):
    system, sv = _view(name)
    ref = surface_frames(system)
    assert len(sv.vertex_frames) == len(ref)
    for fa, fb in zip(sv.vertex_frames, ref, strict=True):
        assert fa == fb
    s = sv.vertex_s_mm
    t = system.surfaces[0].thickness
    assert s[0] == -t if math.isinf(t) else abs(s[0] + t) <= TOL_FRAME
    acc = 0.0
    for k in range(1, len(s)):
        assert abs(s[k] - acc) <= TOL_FRAME
        acc += abs(system.surfaces[k].thickness)
    assert sv.s_range == (-20.0, s[-1])


@pytest.mark.parametrize("name", FOLDED)
def test_folded_chief_turns_and_display_stays_on_unfolded_axis(name):
    _, sv = _view(name, n_rays=1)
    assert sv.ray_valid[0]
    p = sv.ray_paths[0]
    seg = np.diff(p, axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-9]
    cosang = float(seg[0] @ seg[-1] / (np.linalg.norm(seg[0]) * np.linalg.norm(seg[-1])))
    assert math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) > 1.0
    assert abs(sv.ray_sh[0, -1, 0] - sv.vertex_s_mm[-1]) <= TOL_FRAME + TOL_SAG
    assert abs(sv.ray_sh[0, -1, 1]) <= TOL_SAG


def test_mirror_fold_display_s_and_global_legs():
    system, sv = _view("mirror_fold", n_rays=1)
    for k in range(1, len(system.surfaces)):
        assert abs(sv.ray_sh[0, k, 0] - sv.vertex_s_mm[k]) <= TOL_SAG
        assert abs(sv.ray_sh[0, k, 1]) <= TOL_SAG
    p = sv.ray_paths[0]
    leg_in, leg_out = p[2] - p[1], p[5] - p[4]
    assert abs(np.linalg.norm(leg_out) - abs(system.surfaces[4].thickness)) <= TOL_SAG
    assert abs(float(leg_in @ leg_out)) <= TOL_SAG * np.linalg.norm(leg_in) * np.linalg.norm(leg_out)
    assert np.max(np.abs(p[2] - (0.0, 0.0, 50.0))) <= TOL_SAG
    assert np.max(np.abs(p[5] - (0.0, 40.0, 50.0))) <= TOL_SAG


def test_rays_start_on_source_plane_and_fields_are_tagged():
    system, wl = _load("LA1131")
    sv = build_side_view(system, _GLASS, wl, 5, fields=((0.0, 0.0), (0.0, 2.0)))
    assert sv.ray_paths.shape[0] == 10
    assert list(sv.ray_field) == [0] * 5 + [1] * 5
    assert sv.s_range[0] == min(-0.2 * sv.vertex_s_mm[-1], -10.0)
    assert np.allclose(sv.ray_paths[:, 0, 2], sv.s_range[0])
    assert np.allclose(sv.ray_sh[:, 0, 0], sv.s_range[0])


def test_point_like_source_rays_diverge_from_the_source_point():
    system, wl = _load("LA1131")
    led = LedSource(emitter_mm=(0.0, 0.0), spectrum=None, pattern="lambertian", pattern_param=1.0, distance_mm=100.0)  # type: ignore[arg-type]
    sv = build_side_view(system, _GLASS, wl, 5, source=led)
    assert np.allclose(sv.ray_paths[:, 0], [0.0, 0.0, -100.0])
    assert sv.ray_valid.all()


def test_input_validation():
    system, wl = _load("LA1131")
    with pytest.raises(ValueError, match="n_rays"):
        build_side_view(system, _GLASS, wl, 0)
    with pytest.raises(ValueError, match="odd n_rays"):
        build_side_view(system, _GLASS, wl, 4)
    with pytest.raises(ValueError, match="fan"):
        build_side_view(system, _GLASS, wl, 5, fan="spiral")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fields"):
        build_side_view(system, _GLASS, wl, 3, fields=())


def test_meridional_fan_contains_the_chief_ray_through_the_decentred_aperture_centre():
    system, wl = _load("MPD124-M01")
    view = build_side_view(system, _GLASS, wl, 5)
    stop = system.stop_index
    ap = system.surfaces[stop].apertures[0]
    m = np.array(surface_frames(system)[stop].matrix)
    chief = view.ray_paths[2, stop]  # middle of 5
    local = (chief - m[:3, 3]) @ m[:3, :2]
    np.testing.assert_allclose(local, [ap.dx, ap.dy], atol=1e-9)
    assert view.ray_valid[2]


@pytest.mark.parametrize("name", ["landscape", "LA1131"])  # finite object (DISZ0 = 80) and object at infinity
def test_point_source_off_axis_every_ray_starts_at_the_source_point(name):
    system, wl = _load(name)
    src = PointSource(wl_um=wl, xy_mm=(5.0, 0.0), distance_mm=150.0, na=0.1)
    for plane in ("yz", "xz"):
        sv = build_side_view(system, _GLASS, wl, 5, source=src, plane=plane)
        assert sv.ray_valid.all()
        assert np.allclose(sv.ray_paths[:, 0], [5.0, 0.0, -150.0], atol=TOL_SAG)
        assert sv.s_range[0] == -150.0


def test_ninety_degree_field_raises_value_error():
    system, wl = _load("LA1131")
    with pytest.raises(ValueError):
        build_side_view(system, _GLASS, wl, 3, fields=((0.0, 90.0),))


@pytest.mark.parametrize(
    ("aps", "plane", "expected"),
    [
        (((3.0, 3.0, 0.0, 0.0), (5.0, 5.0, 0.0, 0.0)), "yz", 5.0),
        (((5.0, 5.0, 0.0, 0.0), (3.0, 3.0, 0.0, 0.0)), "yz", 5.0),
        (((3.0, 3.0, 0.0, 1.0), (4.0, 4.0, 0.0, 0.0)), "yz", 4.0),
        (((3.0, 3.0, 0.0, 2.5), (4.0, 4.0, 0.0, 0.0)), "yz", 5.5),
    ],
    ids=["clap-then-flap", "flap-then-clap", "centred-wins", "decentred-wins"],
)
def test_outline_covers_the_union_of_the_apertures(aps, plane, expected):
    """I3 R3 LOW 6: a surface with CLAP + FLAP (or any two clear apertures) is drawn over the largest
    half width, not over whichever aperture comes first."""
    from dataclasses import replace

    from optray.contracts.zmx_types import Aperture
    from optray.gui.adapters.side_view_real import _clear_half_width

    system, _ = _load("LA1131")
    apertures = tuple(Aperture("circ", 0.0, a, b, dx, dy, False) for a, b, dx, dy in aps)
    surface = replace(system.surfaces[1], apertures=apertures)
    assert _clear_half_width(surface, plane) == pytest.approx(expected)
