"""trace/source_start: the start s of the side-view rays and of the z cursor range (F-gui-7, F-gui-8)."""

from __future__ import annotations

import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource
from optray.trace.source_start import MIN_LEAD_MM, start_s

INF = float("inf")
VS = [-5.0, 0.0, 10.0, 60.0]
WL_UM = 0.55


def _system(object_mm: float) -> zt.LensSystem:
    return zt.build_system([zt.make_surface(0, "STANDARD", thickness=object_mm), zt.make_surface(1, "STANDARD")])


def test_engine_and_side_view_share_one_rule():
    from optray.gui.adapters import side_view_real

    assert side_view_real.start_s is start_s


@pytest.mark.parametrize(("waist_s", "expected"), [(-50.0, -50.0), (-3.0, -MIN_LEAD_MM), (20.0, -MIN_LEAD_MM)])
def test_laser_starts_at_its_waist_but_at_least_the_minimum_lead_before_surf_1(waist_s, expected):
    laser = LaserSource(wl_um=WL_UM, w0_mm=(0.5, 0.5), waist_s_mm=waist_s, m2=(1.0, 1.0))
    assert start_s(_system(INF), VS, laser) == expected


def test_point_like_sources_start_at_their_distance():
    assert start_s(_system(INF), VS, PointSource(wl_um=WL_UM, xy_mm=(0.0, 0.0), distance_mm=35.0, na=0.1)) == -35.0
    led = LedSource(
        emitter_mm=(0.0, 0.0),
        spectrum=None,
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=12.0,  # type: ignore[arg-type]
    )
    assert start_s(_system(INF), VS, led) == -12.0


def test_no_source_finite_object_starts_at_the_object_vertex():
    assert start_s(_system(5.0), VS, None) == VS[0]


def test_no_source_infinite_object_leads_by_a_fifth_of_the_system():
    assert start_s(_system(INF), VS, None) == -12.0
    assert start_s(_system(INF), [0.0, 1.0], None) == -MIN_LEAD_MM


def test_infinite_image_gap_leads_by_a_fifth_of_the_last_finite_vertex():
    """W7 core M1: with ``DISZ INFINITY`` before the image the last vertex is at s = inf; the lead is taken over the
    last finite vertex, so the start stays finite."""
    assert start_s(_system(INF), [0.0, 0.0, 60.0, INF], None) == -12.0
    assert start_s(_system(INF), [0.0, 0.0, 1.0, INF], None) == -MIN_LEAD_MM
