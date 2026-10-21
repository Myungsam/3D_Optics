"""AC-5: lateral shift of a 10 mm N-BK7 plane-parallel plate vs the exact Snell formula (plan l.781).

The real tracer (ENTRYPOINTS["trace"]) is run on ``plate``, ``plate_coordbrk20`` and ``plate_scbd20`` for
theta in ac_constants [ac05].incidence_deg in the x and y planes of incidence. The reference is
``t sin(i) (1 - cos(i) / sqrt(n^2 - sin^2(i)))`` evaluated inside the test, with n(lambda) from an independent
Sellmeier evaluation of the N-BK7 record in ``tests/data/glass_fixture.json``.

Tilted variants: the plate normal is Rx(alpha) z = (0, -sin(alpha), cos(alpha)) (right-handed tilt about x), so the
incidence angle is arccos(d . normal). In the x plane of incidence this is sign independent; in the y plane it is
theta + alpha.
"""

from __future__ import annotations

import importlib
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import RayBundle

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac05"]

# variant -> (file name, tilt about x in deg, row of TraceResult that is the plate's exit face)
# Row k >= 1 is surface start_surface + k - 1 (D11). plate: SURF 2 is the back face; plate_coordbrk20:
# SURF 1 is the COORDBRK, SURF 2 front face, SURF 3 back face; plate_scbd20: SURF 2 is the back face.
_VARIANTS = {
    "plate": (C["plate_file"], 0.0, 2),
    "plate_coordbrk20": ("plate_coordbrk20.zmx", C["coordbrk_tilt_deg"], 3),
    "plate_scbd20": ("plate_scbd20.zmx", C["scbd_tilt_deg"], 2),
}
_THETAS = C["incidence_deg"]
_AZIMUTHS = C["azimuths"]
_TOL = C["tol_abs_mm"]  # ac05.tol_abs_mm
_OFFSETS_MM = (0.0, 1.0, -1.0)  # parallel rays displaced perpendicular to the plane of incidence


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _n_bk7(wl_um: float) -> float:
    """Independent Sellmeier-1 evaluation of the N-BK7 fixture record (coefficients [c0, B1, C1, B2, C2, B3, C3])."""
    records = json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
    rec = next(r["record"] for r in records if r["record"]["name"] == C["plate_glass"])
    c = rec["coefficients"]
    l2 = wl_um * wl_um
    return math.sqrt(1.0 + sum(c[i] * l2 / (l2 - c[i + 1]) for i in (1, 3, 5)))


def _snell_shift(t_mm: float, incidence_rad: float, n: float) -> float:
    s = math.sin(incidence_rad)
    return t_mm * s * (1.0 - math.cos(incidence_rad) / math.sqrt(n * n - s * s))


def _direction(theta_deg: float, azimuth: str) -> np.ndarray:
    th = math.radians(theta_deg)
    if azimuth == "x":
        return np.array([math.sin(th), 0.0, math.cos(th)])
    return np.array([0.0, math.sin(th), math.cos(th)])


def _bundle(theta_deg: float, azimuth: str) -> RayBundle:
    d = _direction(theta_deg, azimuth)
    perp = np.array([0.0, 1.0, 0.0]) if azimuth == "x" else np.array([1.0, 0.0, 0.0])
    # every ray starts 5 mm upstream of the SURF 1 vertex plane along its own direction
    pos = np.array([off * perp - 5.0 * d for off in _OFFSETS_MM])
    return RayBundle(pos=pos, dir=np.tile(d, (len(_OFFSETS_MM), 1)), wl_um=C["lambda_um"], surface_index=0)


def _trace(variant: str, theta_deg: float, azimuth: str):
    fname, _tilt, _row = _VARIANTS[variant]
    loaded = _resolve("load_zmx")(_DATA / "zmx" / fname)
    assert loaded.ok, loaded.message
    glass = _resolve("default_glass_provider")()
    rays = _bundle(theta_deg, azimuth)
    res = _resolve("trace")(loaded.system, rays, glass)
    return rays, res


def _expected_shift(variant: str, theta_deg: float, azimuth: str) -> float:
    tilt = math.radians(_VARIANTS[variant][1])
    normal = np.array([0.0, -math.sin(tilt), math.cos(tilt)])
    cos_i = float(np.dot(_direction(theta_deg, azimuth), normal))
    return _snell_shift(C["plate_thickness_mm"], math.acos(cos_i), _n_bk7(C["lambda_um"]))


def _measured_shifts(variant: str, theta_deg: float, azimuth: str):
    """Perpendicular distance of each exit-face hit from its undeviated (incident) line."""
    rays, res = _trace(variant, theta_deg, azimuth)
    row = _VARIANTS[variant][2]
    d0 = rays.dir
    rel = res.pos[row] - rays.pos
    along = np.sum(rel * d0, axis=1, keepdims=True)
    return np.linalg.norm(rel - along * d0, axis=1), res, rays, row


_CASES = [(v, th, az) for v in _VARIANTS for th in _THETAS for az in _AZIMUTHS]
_IDS = [f"{v}-{th:g}deg-{az}" for v, th, az in _CASES]


@pytest.mark.ac("AC-5")
@pytest.mark.wip
def test_oracle_reproduces_published_shift_at_30_degrees():
    shift = _snell_shift(C["plate_thickness_mm"], math.radians(30.0), _n_bk7(C["lambda_um"]))
    assert shift == pytest.approx(C["shift_at_30deg_mm"], abs=5e-6)  # shift_at_30deg_mm has 6 digits


@pytest.mark.ac("AC-5")
@pytest.mark.wip
@pytest.mark.parametrize(("variant", "theta", "azimuth"), _CASES, ids=_IDS)
def test_lateral_shift_matches_exact_snell_within_tolerance(variant, theta, azimuth):
    shifts, _res, _rays, _row = _measured_shifts(variant, theta, azimuth)
    expected = _expected_shift(variant, theta, azimuth)
    assert np.max(np.abs(shifts - expected)) <= _TOL


@pytest.mark.ac("AC-5")
@pytest.mark.wip
@pytest.mark.parametrize(("variant", "theta", "azimuth"), _CASES, ids=_IDS)
def test_all_rays_trace_validly_through_the_plate(variant, theta, azimuth):
    _shifts, res, rays, _row = _measured_shifts(variant, theta, azimuth)
    assert res.valid.all()
    assert res.pos.shape[1] == len(rays.pos)


@pytest.mark.ac("AC-5")
@pytest.mark.wip
@pytest.mark.parametrize(("variant", "theta", "azimuth"), _CASES, ids=_IDS)
def test_exit_ray_is_parallel_to_incident_ray(variant, theta, azimuth):
    _shifts, res, rays, row = _measured_shifts(variant, theta, azimuth)
    d_out = res.dir[row]
    assert np.allclose(d_out, rays.dir, atol=1e-9)


@pytest.mark.ac("AC-5")
@pytest.mark.wip
@pytest.mark.parametrize("variant", list(_VARIANTS))
def test_normal_incidence_has_zero_shift_on_untilted_plate_only(variant):
    shifts, _res, _rays, _row = _measured_shifts(variant, 0.0, "x")
    expected = _expected_shift(variant, 0.0, "x")
    if _VARIANTS[variant][1] == 0.0:
        assert np.max(shifts) <= _TOL
    else:
        assert expected > 0.0
        assert np.max(np.abs(shifts - expected)) <= _TOL


@pytest.mark.ac("AC-5")
@pytest.mark.wip
@pytest.mark.parametrize("variant", list(_VARIANTS))
def test_shift_is_independent_of_ray_offset_within_the_bundle(variant):
    shifts, _res, _rays, _row = _measured_shifts(variant, 30.0, "x")
    assert np.ptp(shifts) <= _TOL


@pytest.mark.ac("AC-5")
@pytest.mark.wip
def test_plate_shift_at_30_degrees_matches_published_value():
    shifts, _res, _rays, _row = _measured_shifts("plate", 30.0, "x")
    assert np.max(np.abs(shifts - C["shift_at_30deg_mm"])) <= 5e-6  # published value has 6 digits
