"""AC-16: distortion of the 5x5 object grid (plan §5 AC-16, ac_constants [ac16]).

Setup: synthetic ``landscape.zmx`` (LA1131, convex side to the object, STOP r = 3 mm 20 mm before the
lens vertex, object plane 100 mm before the lens vertex, image at the paraxial conjugate).
Object points are pupil-filling ``PointSource`` emitters with a per-point (chief-ray) frame.

Oracles live inside this file: a stdlib 2-D meridional trace (Snell in vector form, Sellmeier index from
``tests/data/glass_fixture.json``) and a geometric pupil-grid spot centroid.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import engine_api
from optray.contracts.optics_types import RayBundle
from optray.contracts.source_imaging_types import PointSource
from optray.contracts.wave_types import GridSpec

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac16"]  # [ac16]

_HEIGHTS = C["object_heights_mm"]  # [ac16].object_heights_mm
_DX_MM = C["dx_um"] * 1e-3  # [ac16].dx_um
_GRID_POINTS = [(hx, hy) for hx in _HEIGHTS for hy in _HEIGHTS]
_H_MAX = max(_HEIGHTS)


def _ep(name: str):
    """Resolve an implementation through ``ENTRYPOINTS`` ("module:attr")."""
    module, attr = engine_api.ENTRYPOINTS[name].split(":")
    return getattr(import_module(module), attr)


def _load_system():
    result = _ep("load_zmx")(_DATA / "zmx" / C["lens_file"])  # [ac16].lens_file
    assert result.ok, result.message
    return result.system


def _glass():
    return _ep("default_glass_provider")()


# --- independent oracle: 2-D meridional chief-ray trace --------------------------------------------------


def _fixture_geometry() -> dict[str, float]:
    """Radius and gaps read straight from the fixture text (not through the parser under test)."""
    text = (_DATA / "zmx" / C["lens_file"]).read_text(encoding="ascii")
    blocks = {int(m.group(1)): m.group(2) for m in re.finditer(r"SURF (\d+)\n(.*?)(?=\nSURF |\nBLNK)", text, re.S)}

    def num(surf: int, key: str) -> float:
        return float(re.search(rf"^\s*{key} (\S+)", blocks[surf], re.M).group(1))

    return {
        "R": 1.0 / num(2, "CURV"),
        "gap_stop_front": num(1, "DISZ"),
        "thickness": num(2, "DISZ"),
        "gap_back_image": num(3, "DISZ"),
        "gap_obj_stop": num(0, "DISZ"),
    }


def _nbk7(wl_um: float) -> float:
    """Sellmeier (formula 2) from the bundled fixture record; independent of ``glass.formulas``."""
    records = json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
    coeffs = next(r["record"]["coefficients"] for r in records if r["record"]["name"] == "N-BK7")
    lam2 = wl_um * wl_um
    n2 = 1.0 + coeffs[0] + sum(
        coeffs[i] * lam2 / (lam2 - coeffs[i + 1]) for i in range(1, len(coeffs) - 1, 2)
    )
    return math.sqrt(n2)


def _snell(d: tuple[float, float], normal: tuple[float, float], n1: float, n2: float) -> tuple[float, float]:
    """Vector Snell; ``normal`` is a unit vector pointing against the incoming ray."""
    cos_i = -(d[0] * normal[0] + d[1] * normal[1])
    r = n1 / n2
    k = 1.0 - r * r * (1.0 - cos_i * cos_i)
    a = r * cos_i - math.sqrt(k)
    return (r * d[0] + a * normal[0], r * d[1] + a * normal[1])


def _oracle_chief_height(h_mm: float) -> float:
    """Signed chief-ray height (mm) at the image plane for object height ``h_mm`` (meridional)."""
    g = _fixture_geometry()
    n = _nbk7(C["lambda_um"])  # [ac16].lambda_um
    z_front = g["gap_stop_front"]
    z_back = z_front + g["thickness"]
    z_image = z_back + g["gap_back_image"]
    # object plane at z = -gap_obj_stop, stop centre at (y, z) = (0, 0)
    d = (-h_mm, g["gap_obj_stop"])
    norm = math.hypot(*d)
    d = (d[0] / norm, d[1] / norm)
    y_stop = h_mm + (0.0 + g["gap_obj_stop"]) / d[1] * d[0]
    # front sphere: centre on the axis at z_front + R
    cz = z_front + g["R"]
    oy, oz = y_stop, -cz
    b = oy * d[0] + oz * d[1]
    c = oy * oy + oz * oz - g["R"] ** 2
    t = -b - math.sqrt(b * b - c)
    qy, qz = y_stop + t * d[0], t * d[1]
    nrm = (qy / g["R"], (qz - cz) / g["R"])  # outward sphere normal
    if d[0] * nrm[0] + d[1] * nrm[1] > 0.0:
        nrm = (-nrm[0], -nrm[1])
    d2 = _snell(d, nrm, 1.0, n)
    t = (z_back - qz) / d2[1]
    q2y = qy + t * d2[0]
    d3 = _snell(d2, (0.0, -1.0), n, 1.0)
    return q2y + (z_image - z_back) / d3[1] * d3[0]


def _distortion_pct(y_chief_mm: float, h_mm: float) -> float:
    ideal = abs(C["paraxial_magnification"] * h_mm)  # [ac16].paraxial_magnification
    return (abs(y_chief_mm) - ideal) / ideal * 100.0


# --- code-under-test plumbing ------------------------------------------------------------------------------


def _object_plane_z(system) -> float:
    return _ep("surface_frames")(system)[0].matrix[2][3]


def _chief_image_xy(system, glass, hx_mm: float, hy_mm: float) -> tuple[float, float]:
    z0 = _object_plane_z(system)
    chief = _ep("aim_chief_ray")(system, (hx_mm, hy_mm, z0), C["lambda_um"], glass)
    res = _ep("trace")(system, chief, glass)
    assert bool(res.valid[0]), "chief ray failed to trace"
    return float(res.pos[-1, 0, 0]), float(res.pos[-1, 0, 1])


def _chief_image_height(system, glass, hy_mm: float) -> float:
    return _chief_image_xy(system, glass, 0.0, hy_mm)[1]


def _point_source(system, hx_mm: float, hy_mm: float) -> PointSource:
    """Pupil-filling emitter: NA = emitter_na_factor x sin(STOP half-angle seen from the point)."""
    distance = system.surfaces[0].thickness  # object plane to SURF 1 (the STOP) vertex (D12, D19)
    dist_to_stop = math.sqrt(distance**2 + hx_mm**2 + hy_mm**2)
    half_angle = math.atan(C["stop_radius_mm"] / dist_to_stop)  # [ac16].stop_radius_mm
    return PointSource(
        wl_um=C["lambda_um"],
        xy_mm=(hx_mm, hy_mm),
        distance_mm=distance,
        na=C["emitter_na_factor"] * math.sin(half_angle),  # [ac16].emitter_na_factor
    )


def _wave_image_field(system, glass, hx_mm: float, hy_mm: float):
    # The pipeline picks its own pitch and adapts its grid (auto_promote): a fixed dx would fix the INPUT-plane
    # pitch and crop the 1.2x-NA source cone (I5 rca-ac16 T2/T3). [ac16].dx_um is the IMAGE sampling, applied by
    # resampling the image-plane field (contract v1.9 C3).
    grid = GridSpec(n=C["n"], pad=2)  # [ac16].n
    pipeline = _ep("wave_pipeline")(system, glass, _point_source(system, hx_mm, hy_mm), grid, "ray")
    cache = pipeline.build_cache()
    raw = cache.at(cache.s_range()[1])  # image plane = last surface
    return _ep("resample_to_grid")(raw, GridSpec(n=C["n"], dx_mm=_DX_MM, dy_mm=_DX_MM))  # [ac16].dx_um


def _wave_centroid_local(field) -> tuple[float, float]:
    """Intensity centroid (mm) in the field's own chief-ray frame; chief ray at pixel (ny//2, nx//2)."""
    intensity = np.abs(field.u.astype(np.complex128)) ** 2
    ny, nx = intensity.shape
    total = intensity.sum()
    cx = float((intensity.sum(axis=0) * (np.arange(nx) - nx // 2)).sum() / total) * field.dx
    cy = float((intensity.sum(axis=1) * (np.arange(ny) - ny // 2)).sum() / total) * field.dy
    return cx, cy


def _geometric_centroid_local(system, glass, field, hx_mm: float, hy_mm: float) -> tuple[float, float]:
    """Centroid of the geometric spot (pupil_rays x pupil_rays grid over the STOP) on the field's plane."""
    frames = _ep("surface_frames")(system)
    obj = np.array([hx_mm, hy_mm, frames[0].matrix[2][3]])
    stop_origin = np.array([frames[1].matrix[r][3] for r in range(3)])
    n_pupil = C["pupil_rays"]  # [ac16].pupil_rays
    r_stop = C["stop_radius_mm"]
    g = (np.arange(n_pupil) + 0.5) / n_pupil * 2.0 - 1.0
    px, py = np.meshgrid(g * r_stop, g * r_stop)
    inside = (px**2 + py**2) <= r_stop**2
    targets = np.stack([px[inside], py[inside], np.zeros(inside.sum())], axis=1) + stop_origin
    dirs = targets - obj
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bundle = RayBundle(pos=np.tile(obj, (len(dirs), 1)), dir=dirs, wl_um=C["lambda_um"], surface_index=0)
    res = _ep("trace")(system, bundle, glass)
    assert res.valid.all(), "geometric pupil rays must all reach the image surface"
    p, d = res.pos[-1], res.dir[-1]
    m = np.array(field.frame.matrix)
    ex, ey, ez, origin = m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3]
    t = ((origin - p) @ ez) / (d @ ez)
    hit = p + t[:, None] * d
    return float(((hit - origin) @ ex).mean()), float(((hit - origin) @ ey).mean())


# --- tests -------------------------------------------------------------------------------------------------


@pytest.mark.ac("AC-16")
def test_distortion_at_corner_field_exceeds_five_pixels():
    """Precondition (A8, R5): |y_chief - m*h| >= min_measurable_dx_multiple * dx at h = 10 mm."""
    y_chief = _oracle_chief_height(_H_MAX)
    measurable = abs(abs(y_chief) - abs(C["paraxial_magnification"] * _H_MAX))
    assert measurable >= C["min_measurable_dx_multiple"] * _DX_MM  # [ac16].min_measurable_dx_multiple


@pytest.mark.ac("AC-16")
def test_distortion_um_spans_distortion_px_pixels():
    """[ac16].distortion_um / dx_um rounds to distortion_px (45 px at 4 um)."""
    assert round(C["distortion_um"] / C["dx_um"]) == C["distortion_px"]


@pytest.mark.ac("AC-16")
def test_fixture_places_object_100mm_and_stop_20mm_before_lens_vertex():
    """The synthetic fixture honours the [ac16] layout (object/stop distances before the lens vertex)."""
    system = _load_system()
    stop_to_lens = system.surfaces[1].thickness
    obj_to_stop = system.surfaces[0].thickness
    assert system.stop_index == 1
    assert stop_to_lens == pytest.approx(C["stop_before_v1_mm"])
    assert obj_to_stop + stop_to_lens == pytest.approx(C["object_before_v1_mm"])


@pytest.mark.ac("AC-16")
def test_oracle_chief_ray_height_at_10mm_matches_plan_value():
    """Real chief-ray height at h = 10 mm is chief_ray_height_mm (9.750), to within tol_distortion_pp of the image height."""
    tol_mm = C["tol_distortion_pp"] / 100.0 * C["paraxial_image_height_mm"]
    assert abs(_oracle_chief_height(_H_MAX)) == pytest.approx(C["chief_ray_height_mm"], abs=tol_mm)


@pytest.mark.ac("AC-16")
def test_oracle_distortion_percent_at_10mm_matches_plan_value():
    """Distortion at h = 10 mm equals distortion_pct (-1.819 %) within tol_distortion_pp (percentage points)."""
    pct = _distortion_pct(_oracle_chief_height(_H_MAX), _H_MAX)
    assert pct == pytest.approx(C["distortion_pct"], abs=C["tol_distortion_pp"])


@pytest.mark.ac("AC-16")
def test_oracle_distortion_um_at_10mm_matches_plan_value():
    """Distortion at h = 10 mm in micrometres equals distortion_um (180.6) within tol_distortion_pp of the image height."""
    y_chief = _oracle_chief_height(_H_MAX)
    got_um = (abs(C["paraxial_magnification"] * _H_MAX) - abs(y_chief)) * 1e3
    tol_um = C["tol_distortion_pp"] / 100.0 * C["paraxial_image_height_mm"] * 1e3
    assert got_um == pytest.approx(C["distortion_um"], abs=tol_um)


@pytest.mark.ac("AC-16")
def test_oracle_distortion_um_at_5mm_matches_plan_value():
    """Distortion at h = 5 mm equals distortion_at_5mm_um (22.4) within tol_distortion_pp of the ideal height."""
    h = 5.0
    ideal = abs(C["paraxial_magnification"] * h)
    got_um = (ideal - abs(_oracle_chief_height(h))) * 1e3
    assert got_um == pytest.approx(C["distortion_at_5mm_um"], abs=C["tol_distortion_pp"] / 100.0 * ideal * 1e3)


@pytest.mark.ac("AC-16")
@pytest.mark.parametrize("h", [-10.0, -5.0, 5.0, 10.0])
def test_traced_chief_ray_height_matches_meridional_oracle(h):
    """trace() of the aimed chief ray equals the stdlib meridional oracle within tol_chief_vs_oracle_mm."""
    system, glass = _load_system(), _glass()
    assert _chief_image_height(system, glass, h) == pytest.approx(
        _oracle_chief_height(h), abs=C["tol_chief_vs_oracle_mm"]
    )  # [ac16].tol_chief_vs_oracle_mm


@pytest.mark.ac("AC-16")
def test_traced_diagonal_chief_ray_lies_on_the_radial_oracle_point():
    """hx = hy = h_max: the lens is rotationally symmetric, so the image point is the meridional
    oracle at the radial height hypot(hx, hy), along the same azimuth (a sign of -1 for the inverted image)."""
    system, glass = _load_system(), _glass()
    h = _H_MAX
    r = math.hypot(h, h)
    y_radial = _oracle_chief_height(r)  # signed meridional height for an object at +r
    x, y = _chief_image_xy(system, glass, h, h)
    tol = C["tol_chief_vs_oracle_mm"]  # [ac16].tol_chief_vs_oracle_mm
    assert x == pytest.approx(y_radial * h / r, abs=tol)
    assert y == pytest.approx(y_radial * h / r, abs=tol)


@pytest.mark.ac("AC-16")
def test_traced_on_axis_chief_ray_stays_on_the_axis():
    system, glass = _load_system(), _glass()
    x, y = _chief_image_xy(system, glass, 0.0, 0.0)
    assert (x, y) == (pytest.approx(0.0, abs=C["tol_chief_vs_oracle_mm"]),) * 2


@pytest.mark.ac("AC-16")
def test_traced_horizontal_chief_ray_matches_vertical_one_by_symmetry():
    system, glass = _load_system(), _glass()
    x, y = _chief_image_xy(system, glass, _H_MAX, 0.0)
    assert x == pytest.approx(_oracle_chief_height(_H_MAX), abs=C["tol_chief_vs_oracle_mm"])
    assert y == pytest.approx(0.0, abs=C["tol_chief_vs_oracle_mm"])


@pytest.mark.ac("AC-16")
def test_traced_distortion_percent_at_10mm_matches_plan_value():
    """Distortion from the traced chief ray at h = 10 mm is distortion_pct within tol_distortion_pp."""
    system, glass = _load_system(), _glass()
    pct = _distortion_pct(_chief_image_height(system, glass, _H_MAX), _H_MAX)
    assert pct == pytest.approx(C["distortion_pct"], abs=C["tol_distortion_pp"])


@pytest.mark.ac("AC-16")
@pytest.mark.slow
@pytest.mark.parametrize(("hx", "hy"), _GRID_POINTS, ids=[f"hx{hx:+g}_hy{hy:+g}" for hx, hy in _GRID_POINTS])
def test_wave_centroid_matches_geometric_spot_centroid(hx, hy):
    """Pupil-filling point emitter (per-point frame): |wave centroid - geometric spot centroid| <= tol_centroid_px px."""
    system, glass = _load_system(), _glass()
    field = _wave_image_field(system, glass, hx, hy)
    assert field.u.shape == (C["n"], C["n"])  # [ac16].n
    assert field.dx == pytest.approx(_DX_MM)
    wx, wy = _wave_centroid_local(field)
    gx, gy = _geometric_centroid_local(system, glass, field, hx, hy)
    assert math.hypot(wx - gx, wy - gy) <= C["tol_centroid_px"] * _DX_MM  # [ac16].tol_centroid_px
