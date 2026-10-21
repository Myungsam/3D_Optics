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
from optray.contracts.optics_types import RayBundle, RayFailure
from optray.contracts.zmx_types import Aperture, Decenter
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


class LensGlass(AirGlass):
    """Air everywhere except n after SURF 1 (a singlet SURF 1-2 in air)."""

    def __init__(self, n_surfaces: int, n: float = 1.5):
        self.media = (1.0, n) + (1.0,) * (n_surfaces - 2)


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
    glass = LensGlass(4)
    chief = aim_chief_ray(system, (0.0, 7.0, -60.0), 0.55, glass)
    assert stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM
    # the glass bends the ray, so the launch direction is not the straight line to the stop centre (z = 8)
    straight = np.array([0.0, -7.0, 68.0]) / math.hypot(7.0, 68.0)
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


@pytest.mark.parametrize("field", [(0.0, 90.0), (0.0, 135.0), (-90.0, 0.0), (95.0, 1.0)])
def test_field_angles_of_90_degrees_or_more_raise(field):
    # R2 L3: tan is pi-periodic, so 135 deg used to alias to -45 deg
    system = zt.build_system([std(0, INF), std(1, 20.0, is_stop=True), std(2)])
    with pytest.raises(ValueError, match="field angle"):
        aim_chief_ray(system, (*field, 0.0), 0.55, AirGlass(3))


def test_aperture_before_the_stop_does_not_block_aiming_and_the_trace_reports_it():
    """R2 M3: CLAP r = 1 at SURF 1, stop 20 mm behind, 3 deg field. Aiming ignores apertures (geometric
    chief ray, launch y = −20 tan 3 deg); the caller's trace reports VIGNETTED at SURF 1."""
    ap = (Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, False),)
    system = zt.build_system(
        [std(0, INF), std(1, 20.0, apertures=ap), std(2, 30.0, is_stop=True), std(3)], stop_index=2
    )
    glass = AirGlass(4)
    for field_deg, vignetted in ((2.8, False), (3.0, True)):
        chief = aim_chief_ray(system, (0.0, field_deg, 0.0), 0.55, glass)
        t = math.tan(math.radians(field_deg))
        np.testing.assert_allclose(chief.pos[0], [0.0, -20.0 * t, 0.0], atol=GEOM_TOL)
        res = trace(system, chief, glass)
        if vignetted:
            assert res.fail_reason.tolist() == [RayFailure.VIGNETTED] and res.fail_surface.tolist() == [1]
        else:
            assert res.valid.all() and stop_residual(system, glass, chief) <= RESIDUAL_TOL_MM


def test_obscuration_at_the_stop_does_not_block_aiming():
    obs = (Aperture("circ", 0.0, 0.5, 0.5, 0.0, 0.0, True),)
    system = zt.build_system(
        [std(0, INF), std(1, 20.0), std(2, 30.0, is_stop=True, apertures=obs), std(3)], stop_index=2
    )
    chief = aim_chief_ray(system, (0.0, 3.0, 0.0), 0.55, AirGlass(4))
    np.testing.assert_allclose(chief.pos[0], [0.0, -20.0 * math.tan(math.radians(3.0)), 0.0], atol=GEOM_TOL)


def _refracting_system(object_distance: float, curv: float = 0.03, thickness: float = 8.0):
    return zt.build_system(
        [std(0, object_distance), std(1, thickness, curv=curv, glass_name="G"), std(2, 30.0, is_stop=True), std(3)],
        stop_index=2,
    )


FAR_FIELD_DEG = 5.0
FAR_LENS = (0.2, 3.0)
"""R = 5 mm front sphere, 3 mm thick: a ray displaced 10 mm at the lens misses the sphere."""
FAR_LIMIT_TOL_MM = {1e3: 1e-1, 1e7: 1e-5, 1e9: 1e-6}
"""Crossing of the global z = 0 plane, finite vs infinite chief ray: the physics differs by
O(lever × launch height / distance) (≈ 10 mm × 1 mm / D), plus the D·eps rounding of a launch from D away."""
FAR_ROUNDOFF_ULPS = 64.0
"""A unit direction launched from D away is resolved to ~eps at the lens, i.e. D·eps there."""


@pytest.mark.parametrize("distance", sorted(FAR_LIMIT_TOL_MM))
def test_far_finite_object_aims_and_tends_to_the_infinite_object_limit(distance):
    """R2 M2: a 1e-6 direction step moved the perturbed rays 10 mm at the lens for D = 1e7 mm."""
    glass = LensGlass(4)
    t = math.tan(math.radians(FAR_FIELD_DEG))
    obj = (0.0, -distance * t, -distance)
    system = _refracting_system(distance, *FAR_LENS)
    chief = aim_chief_ray(system, obj, 0.55, glass)
    np.testing.assert_array_equal(chief.pos[0], obj)
    limit = aim_chief_ray(_refracting_system(INF, *FAR_LENS), (0.0, FAR_FIELD_DEG, 0.0), 0.55, glass)
    d = chief.dir[0]
    y_cross = obj[1] - obj[2] / d[2] * d[1]
    assert y_cross == pytest.approx(limit.pos[0, 1], abs=FAR_LIMIT_TOL_MM[distance])
    assert abs(stop_residual(system, glass, chief)) <= max(
        RESIDUAL_TOL_MM, FAR_ROUNDOFF_ULPS * distance * np.finfo(float).eps
    )


def test_virtual_object_gives_a_plus_z_chief_ray_through_the_object_point():
    """R2 L2: object DISZ −20 puts the object 20 mm behind SURF 1. The chief ray travels +z through the
    stop centre and (virtually) the object point; the path from the object to SURF 1 is negative."""
    system = zt.build_system([std(0, -20.0), std(1, 50.0, is_stop=True), std(2)])
    glass = AirGlass(3)
    obj = np.array([0.0, 1.0, 20.0])
    chief = aim_chief_ray(system, tuple(obj), 0.55, glass)
    np.testing.assert_allclose(chief.dir[0], obj / np.linalg.norm(obj), atol=GEOM_TOL)
    res = trace(system, chief, glass)
    assert res.valid.all()
    np.testing.assert_allclose(res.pos[1, 0], 0.0, atol=GEOM_TOL)
    assert res.opl[1, 0] == pytest.approx(-np.linalg.norm(obj), abs=GEOM_TOL)


def _meridional_stop_height(obj_y: float, obj_z: float, slope: float, n: float) -> float:
    """Independent 2-D trace for ``_refracting_system``: sphere c = 0.03 at z = 0 (air -> n), plane stop at z = 8."""
    radius = 1.0 / 0.03
    norm = math.hypot(slope, 1.0)
    dy, dz = slope / norm, 1.0 / norm
    oy, oz = obj_y, obj_z - radius  # relative to the centre of curvature
    b = oy * dy + oz * dz
    t = -b - math.sqrt(b * b - (oy * oy + oz * oz - radius * radius))
    qy, qz = obj_y + t * dy, obj_z + t * dz
    ny, nz = -qy / radius, (radius - qz) / radius  # unit normal toward the centre, along the propagation
    cos_i = dy * ny + dz * nz
    mu = 1.0 / n
    k = math.sqrt(1.0 - mu * mu * (1.0 - cos_i * cos_i))
    ry, rz = mu * dy + (k - mu * cos_i) * ny, mu * dz + (k - mu * cos_i) * nz
    return qy + (8.0 - qz) / rz * ry


def test_finite_object_refracting_aim_matches_a_meridional_bisection_oracle():
    """R2 L6(e): an oracle independent of the tracer, 200 bisections of the 2-D stop height in the launch slope."""
    n, obj_y, obj_z = 1.5, 7.0, -60.0
    chief = aim_chief_ray(_refracting_system(60.0), (0.0, obj_y, obj_z), 0.55, LensGlass(4, n))
    lo, hi = -0.2, 0.0
    assert _meridional_stop_height(obj_y, obj_z, lo, n) * _meridional_stop_height(obj_y, obj_z, hi, n) < 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (_meridional_stop_height(obj_y, obj_z, mid, n) > 0.0) == (
            _meridional_stop_height(obj_y, obj_z, lo, n) > 0.0
        ):
            lo = mid
        else:
            hi = mid
    assert abs(chief.dir[0, 0]) <= GEOM_TOL
    assert chief.dir[0, 1] / chief.dir[0, 2] == pytest.approx(0.5 * (lo + hi), abs=ORACLE_SLOPE_TOL)


ORACLE_SLOPE_TOL = 1e-10
"""Launch slope vs the 2-D oracle: the accepted 1e-9 mm stop residual over a ~70 mm lever (1.5e-11), with margin."""


def test_tolerance_constant_is_the_operator_value():
    assert aiming.AIM_TOL_MM == RESIDUAL_TOL_MM


# --- v1.7 target_local ------------------------------------------------------------------------------


def _local_stop_hit(system, glass, chief: RayBundle) -> np.ndarray:
    res = trace(system, chief, glass)
    frame = np.array(surface_frames(system)[system.stop_index].matrix)
    return (res.pos[system.stop_index, 0] - frame[:3, 3]) @ frame[:3, :2]


def test_target_local_default_is_the_stop_vertex():
    system = zt.build_system([std(0, 100.0), std(1, 50.0, is_stop=True), std(2)])
    a = aim_chief_ray(system, (0.0, 3.0, -100.0), 0.55, AirGlass(3))
    b = aim_chief_ray(system, (0.0, 3.0, -100.0), 0.55, AirGlass(3), target_local=(0.0, 0.0))
    np.testing.assert_array_equal(a.dir, b.dir)
    np.testing.assert_array_equal(a.pos, b.pos)


def test_decentred_target_finite_object_hand_calculation():
    # plane stop at z = 0, object at (0, 1, -100), target (2, 3): direction (2, 2, 100) / |.|
    system = zt.build_system([std(0, 100.0), std(1, 50.0, is_stop=True), std(2)])
    chief = aim_chief_ray(system, (0.0, 1.0, -100.0), 0.55, AirGlass(3), target_local=(2.0, 3.0))
    expected = np.array([2.0, 2.0, 100.0]) / math.sqrt(4.0 + 4.0 + 1e4)
    np.testing.assert_allclose(chief.dir[0], expected, atol=GEOM_TOL)
    np.testing.assert_allclose(_local_stop_hit(system, AirGlass(3), chief), [2.0, 3.0], atol=GEOM_TOL)


def test_decentred_target_infinite_object_hand_calculation():
    # field 5 deg in y, stop at z = 0 in air: launch (2, 3 - 0, 0)... the hit is where the ray crosses z = 0
    system = zt.build_system([std(0, INF), std(1, 50.0, is_stop=True), std(2)])
    chief = aim_chief_ray(system, (0.0, 5.0, 0.0), 0.55, AirGlass(3), target_local=(2.0, 3.0))
    np.testing.assert_allclose(chief.pos[0], [2.0, 3.0, 0.0], atol=GEOM_TOL)
    assert chief.dir[0, 1] / chief.dir[0, 2] == pytest.approx(math.tan(math.radians(5.0)), abs=GEOM_TOL)
    np.testing.assert_allclose(_local_stop_hit(system, AirGlass(3), chief), [2.0, 3.0], atol=GEOM_TOL)


def test_decentred_target_through_a_refracting_surface():
    system = zt.build_system(
        [std(0, 60.0), std(1, 8.0, curv=0.03, glass_name="G"), std(2, 30.0, is_stop=True), std(3)], stop_index=2
    )
    glass = LensGlass(4)
    chief = aim_chief_ray(system, (0.0, 7.0, -60.0), 0.55, glass, target_local=(1.5, -2.0))
    np.testing.assert_allclose(_local_stop_hit(system, glass, chief), [1.5, -2.0], atol=RESIDUAL_TOL_MM)


def test_mpd124_chief_ray_passes_the_decentred_aperture_centre_unvignetted():
    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    glass = default_glass_provider()
    res = load_zmx(_DATA / "zmx" / "MPD124-M01.zmx", glass=glass)
    assert res.ok, res.message
    system = res.system
    ap = system.surfaces[system.stop_index].apertures[0]
    chief = aim_chief_ray(system, (0.0, 0.0, 0.0), 0.55, glass, target_local=(ap.dx, ap.dy))
    traced = trace(system, chief, glass)
    assert traced.fail_reason[0] == RayFailure.OK
    assert traced.valid[0]
    hit = _local_stop_hit(system, glass, chief)
    np.testing.assert_allclose(hit, [ap.dx, ap.dy], atol=RESIDUAL_TOL_MM)


def _count_aiming_traces(monkeypatch) -> list[int]:
    calls: list[int] = []

    def counting(system, rays, glass, **kw):
        calls.append(len(rays.pos))
        return trace(system, rays, glass, **kw)

    monkeypatch.setattr(aiming, "trace", counting)
    return calls


def test_newton_is_seeded_at_the_target_for_an_infinite_object(monkeypatch):
    """A flat system is linear in the launch position: seeded at ``target_local`` the first ray is already
    on it (one single-ray trace, no Jacobian); seeded at the vertex it would need Newton steps."""
    system = zt.build_system([std(0, INF), std(1, 50.0, is_stop=True), std(2)])
    calls = _count_aiming_traces(monkeypatch)
    aim_chief_ray(system, (0.0, 5.0, 0.0), 0.55, AirGlass(3), target_local=(2.0, 3.0))
    assert calls == [1]


def test_unreachable_target_error_names_the_target():
    system = zt.build_system([std(0, INF), std(1, 5.0, curv=0.2, is_stop=True), std(2)])
    with pytest.raises(ValueError, match=r"target_local=\(50\.0, 0\.0\)"):
        aim_chief_ray(system, (0.0, 0.0, 0.0), 0.55, AirGlass(3), target_local=(50.0, 0.0))
