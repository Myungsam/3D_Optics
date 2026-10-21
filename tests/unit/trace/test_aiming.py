"""trace/aiming: chief-ray aiming against independent oracles (plan §3.1, AimChiefRayFn, AC-16 premise).

Oracles: the on-axis ray, the AC-16 2-D meridional chief-ray trace written in ``tests/ac/test_ac16_distortion.py``
(Snell in stdlib, Sellmeier from the glass fixture), and straight-line hand calculations through air gaps
(decentred stop, tilted COORDBRK frame, infinite object at a field angle).
"""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import RayBundle
from optray.contracts.zmx_types import Decenter
from optray.geometry.frames import surface_frames
from optray.trace import aiming
from optray.trace.aiming import aim_chief_ray
from optray.trace.tracer import trace

_DATA = Path(__file__).parents[2] / "data"
_CONSTANTS = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))
AC16 = _CONSTANTS["ac16"]
OPERATOR = _CONSTANTS["operator"]
INF = math.inf
RESIDUAL_TOL_MM = OPERATOR["newton_tol_mm"]
"""Stop-centre residual bound, ``[operator].newton_tol_mm``."""
GEOM_TOL = 1e-8
"""Hand-calculation agreement: a few residual tolerances."""


class AirGlass:
    """``indices`` only: every medium is air (or the given index per surface)."""

    def __init__(self, n_surfaces: int, n: float = 1.0):
        self.media = (n,) * n_surfaces

    def indices(self, system, wl_um):
        return self.media


def std(i: int, thickness: float = 0.0, **kw) -> zt.Surface:
    return zt.make_surface(i, "STANDARD", thickness=thickness, **kw)


def stop_residual(system, glass, chief: RayBundle) -> float:
    """Distance of the traced hit from the stop's local origin, in the stop plane (mm)."""
    res = trace(system, chief, glass)
    frame = np.array(surface_frames(system)[system.stop_index].matrix)
    hit = res.pos[system.stop_index, 0]
    local = (hit - frame[:3, 3]) @ frame[:3, :2]
    return float(np.hypot(*local))


# --- contract -----------------------------------------------------------------------------------


def test_entrypoint_resolves_to_aim_chief_ray():
    module, attr = ENTRYPOINTS["aim_chief_ray"].split(":")
    assert getattr(importlib.import_module(module), attr) is aim_chief_ray


def test_result_is_a_single_ray_bundle():
    system = zt.build_system([std(0, 100.0), std(1, 50.0, is_stop=True), std(2)])
    chief = aim_chief_ray(system, (3.0, 4.0, -100.0), 0.55, AirGlass(3))
    assert isinstance(chief, RayBundle)
    assert chief.pos.shape == chief.dir.shape == (1, 3)
    assert chief.wl_um == 0.55 and chief.surface_index == 0
    assert abs(np.linalg.norm(chief.dir[0]) - 1.0) < 1e-12


# --- on-axis -------------------------------------------------------------------------------------


@pytest.mark.parametrize("object_distance", [100.0, INF])
def test_on_axis_gives_the_axis_ray(object_distance):
    system = zt.build_system(
        [std(0, object_distance), std(1, 10.0, curv=0.02, glass_name="G"), std(2, 40.0, is_stop=True), std(3)]
    )
    glass = AirGlass(4, 1.5)
    chief = aim_chief_ray(system, (0.0, 0.0, -100.0), 0.55, glass)
    np.testing.assert_allclose(chief.pos[0, :2], 0.0, atol=GEOM_TOL)
    np.testing.assert_allclose(chief.dir[0], [0.0, 0.0, 1.0], atol=GEOM_TOL)


# --- finite object -------------------------------------------------------------------------------


def test_finite_object_hits_the_stop_centre_through_a_refracting_surface():
    system = zt.build_system(
        [std(0, 60.0), std(1, 8.0, curv=0.03, glass_name="G"), std(2, 30.0, is_stop=True), std(3)], stop_index=2
    )
    glass = AirGlass(4, 1.5)
    chief = aim_chief_ray(system, (0.0, 7.0, -60.0), 0.55, glass)
    assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM
    # the glass bends the ray, so the launch direction is not the straight line to the stop centre
    straight = np.array([0.0, -7.0, 98.0]) / math.hypot(7.0, 98.0)
    assert abs(chief.dir[0, 1] - straight[1]) > 1e-3


def test_decentred_stop_paraxial_hand_calculation():
    # SURF 1 plane (STOP) decentred by SCBD dy = 2 mm; object 100 mm before it. Air: a straight line.
    stop = std(1, 50.0, is_stop=True, before=Decenter(0.0, 2.0, 0.0, 0.0, 0.0, 0))
    system = zt.build_system([std(0, 100.0), stop, std(2)])
    glass = AirGlass(3)
    chief = aim_chief_ray(system, (0.0, 0.0, -100.0), 0.55, glass)
    expected = np.array([0.0, 2.0, 100.0]) / math.hypot(2.0, 100.0)
    np.testing.assert_allclose(chief.dir[0], expected, atol=GEOM_TOL)
    res = trace(system, chief, glass)
    np.testing.assert_allclose(res.pos[1, 0], [0.0, 2.0, 0.0], atol=GEOM_TOL)


def test_decentred_stop_off_axis_object_slope():
    # object at y = -5, stop centre at y = +2: slope (2 - (-5)) / 100 = 0.07 exactly
    stop = std(1, 50.0, is_stop=True, before=Decenter(0.0, 2.0, 0.0, 0.0, 0.0, 0))
    system = zt.build_system([std(0, 100.0), stop, std(2)])
    chief = aim_chief_ray(system, (0.0, -5.0, -100.0), 0.55, AirGlass(3))
    assert chief.dir[0, 1] / chief.dir[0, 2] == pytest.approx(0.07, abs=GEOM_TOL)


def test_tilted_coordbrk_frame_puts_the_chief_ray_on_the_tilted_stop_centre():
    # COORDBRK tilts +tx 10 deg (local z turns toward -y), then 30 mm along the tilted axis to the stop plane.
    tx = 10.0
    brk = zt.make_surface(1, "COORDBRK", parm=tuple(enumerate((0.0, 0.0, tx, 0.0, 0.0, 0.0), start=1)), thickness=30.0)
    system = zt.build_system([std(0, 100.0), brk, std(2, 20.0, is_stop=True), std(3)])
    glass = AirGlass(4)
    obj = np.array([0.0, 5.0, -100.0])
    chief = aim_chief_ray(system, tuple(obj), 0.55, glass)
    centre = 30.0 * np.array([0.0, -math.sin(math.radians(tx)), math.cos(math.radians(tx))])
    expected = (centre - obj) / np.linalg.norm(centre - obj)
    np.testing.assert_allclose(chief.dir[0], expected, atol=GEOM_TOL)
    assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM


def test_scbd_tilted_stop_is_aimed_at_its_decentred_centre():
    stop = std(1, 50.0, is_stop=True, before=Decenter(1.0, -2.0, 5.0, -3.0, 0.0, 0))
    system = zt.build_system([std(0, 80.0), stop, std(2)])
    glass = AirGlass(3)
    chief = aim_chief_ray(system, (2.0, 3.0, -80.0), 0.55, glass)
    assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM
    res = trace(system, chief, glass)
    np.testing.assert_allclose(res.pos[1, 0], np.array(surface_frames(system)[1].matrix)[:3, 3], atol=GEOM_TOL)


# --- infinite object -----------------------------------------------------------------------------


def test_infinite_object_field_angle_launch_position_by_hand():
    # Stop plane 20 mm behind the SURF 1 plane; 5 deg about x (field y). The launch point on the SURF 1
    # plane is displaced by -20 tan(5 deg) so the ray reaches the stop centre.
    system = zt.build_system([std(0, INF), std(1, 20.0), std(2, 30.0, is_stop=True), std(3)], stop_index=2)
    glass = AirGlass(4)
    chief = aim_chief_ray(system, (0.0, 5.0, 0.0), 0.55, glass)
    t = math.tan(math.radians(5.0))
    np.testing.assert_allclose(chief.pos[0], [0.0, -20.0 * t, 0.0], atol=GEOM_TOL)
    np.testing.assert_allclose(chief.dir[0], np.array([0.0, t, 1.0]) / math.hypot(t, 1.0), atol=GEOM_TOL)


def test_infinite_object_with_field_angles_in_both_axes():
    system = zt.build_system([std(0, INF), std(1, 20.0, curv=0.0), std(2, 30.0, is_stop=True), std(3)], stop_index=2)
    glass = AirGlass(4)
    chief = aim_chief_ray(system, (3.0, -4.0, 0.0), 0.55, glass)
    tx, ty = math.tan(math.radians(3.0)), math.tan(math.radians(-4.0))
    np.testing.assert_allclose(chief.pos[0, :2], [-20.0 * tx, -20.0 * ty], atol=GEOM_TOL)
    assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM


# --- AC-16 fixture --------------------------------------------------------------------------------


def _ac16_module():
    return importlib.import_module("tests.ac.test_ac16_distortion")


def test_ac16_chief_ray_height_matches_the_meridional_oracle():
    ac16 = _ac16_module()
    system = ac16._load_system()
    glass = ac16._glass()
    h = AC16["object_heights_mm"][-1]
    y_image = ac16._chief_image_height(system, glass, h)
    assert y_image == pytest.approx(ac16._oracle_chief_height(h), abs=AC16["tol_chief_vs_oracle_mm"])
    assert abs(y_image) == pytest.approx(AC16["chief_ray_height_mm"], abs=5e-4)  # constant is rounded to 3 decimals


def test_ac16_symmetric_grid_points_and_residual():
    ac16 = _ac16_module()
    system = ac16._load_system()
    glass = ac16._glass()
    z0 = ac16._object_plane_z(system)
    for hx, hy in ((0.0, -10.0), (5.0, 5.0), (-10.0, 10.0), (0.0, 0.0)):
        chief = aim_chief_ray(system, (hx, hy, z0), AC16["lambda_um"], glass)
        assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM
    x_img, y_img = ac16._chief_image_xy(system, glass, 5.0, -5.0)
    x_ref, y_ref = ac16._chief_image_xy(system, glass, -5.0, 5.0)
    assert (x_img, y_img) == pytest.approx((-x_ref, -y_ref), abs=1e-7)  # rotational symmetry


# --- failure ---------------------------------------------------------------------------------------


def test_unreachable_stop_raises_value_error():
    # R = 1 mm sphere cannot be hit by a ray from y = 500 mm that must reach the stop centre on axis.
    system = zt.build_system(
        [std(0, 10.0), std(1, 10.0, curv=1.0, glass_name="G"), std(2, 10.0, is_stop=True), std(3)], stop_index=2
    )
    with pytest.raises(ValueError, match="reaches the stop|did not converge|stalled|Jacobian"):
        aim_chief_ray(system, (0.0, 500.0, -10.0), 0.55, AirGlass(4, 1.5))


def test_stop_on_the_object_surface_raises():
    system = zt.build_system([std(0, 10.0, is_stop=True), std(1), std(2)])
    with pytest.raises(ValueError, match="object surface"):
        aim_chief_ray(system, (0.0, 0.0, -10.0), 0.55, AirGlass(3))


def test_stop_after_an_infinite_gap_raises():
    system = zt.build_system([std(0, 10.0), std(1, INF), std(2, is_stop=True), std(3)], stop_index=2)
    with pytest.raises(ValueError, match="infinite gap"):
        aim_chief_ray(system, (0.0, 0.0, -10.0), 0.55, AirGlass(4))


def test_tolerance_constant_is_the_operator_value():
    assert aiming.AIM_TOL_MM == RESIDUAL_TOL_MM
