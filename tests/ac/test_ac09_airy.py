"""AC-9: Airy first dark ring (plan §5 AC-9, l.785–795; §2.3(b) l.145–155; R1 l.1013).

Sub-items (numbering follows the plan):

1. ``PARAXIAL`` D = 10 mm, f = 100 mm (N = 10): r₁ = 1.2197·λN ±2 %, ≥ 8 px per r₁.
2. Physics check (ray + Debye): AL100200G at 0.532 µm with a uniform plane wave filling
   ENPD 85 mm. r₁ = 3.8317/(k·sin u′) ±3 %; the numerics facts behind it (exit
   semi-diameter and sin u′ to ``tol_rel_numerics``, wavefront RMS ≤ ``max_wavefront_rms_waves``
   by ``wavefront_rms_reference``, best focus = paraxial focus); k·a⁴/(8z³) ≈ 637 rad > 0.5
   selects Debye (``tol_rel_criterion``).
3. Implementation consistency (Fresnel path): ``PARAXIAL`` ideal parabolic phase,
   a = 41.06 mm, z = 187.5 mm -> 0.6098·λ·z/a ±2 % (not a physical value). The Debye
   (sin-based) radius of the same geometry is only 2.4 % larger, so a separate test requires
   the measurement to be nearer the Fresnel value than the Debye value.
4. Slow aperture: AL100200G with a 10 mm beam -> 1.2197·λ·200/10 ±2 % (Fresnel, ≈ 0.14 rad
   at ``[ac09.slow_aperture].z_mm``).

Reference values and tolerances come from ``tests/data/ac_constants.toml`` ``[ac09.*]``.
Implementations are resolved only through ``ENTRYPOINTS``. The r₁ measurement, the
Debye/Fresnel criterion oracles and the meridional AL100200G trace (prescription read from the
fixture text, N-BK7 from the fixture Sellmeier record) are independent of the code under test.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, RayBundle
from optray.contracts.source_imaging_types import PlaneWaveSource
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    GRID_N_DEFAULT,
    Field,
    GridSpec,
    Medium,
    OutRoute,
    PilotState,
)
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

_TESTS = Path(__file__).resolve().parents[1]
_CONSTANTS = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text("utf-8"))
AC09 = _CONSTANTS["ac09"]
PARAXIAL = AC09["paraxial"]  # [ac09.paraxial]
PHYSICS = AC09["physics"]  # [ac09.physics]
FRESNEL = AC09["fresnel_consistency"]  # [ac09.fresnel_consistency]
SLOW = AC09["slow_aperture"]  # [ac09.slow_aperture]
AL100200G_ZMX = _TESTS / "data" / "zmx" / f"{PHYSICS['part']}.zmx"
GLASS_FIXTURE = _TESTS / "data" / "glass_fixture.json"

# Wavefront RMS sampling (design inputs, not tolerances): a meridional fan over the filled pupil
# radius with the annulus weight h, and the paraxial-focus ray at this fraction of ENPD/2.
RMS_FAN_RAYS = 512
PARAXIAL_RAY_FRACTION = 1e-4

pytestmark = [pytest.mark.ac("AC-9"), pytest.mark.wip]


def _load(key: str):
    import importlib

    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _route_index(route: str) -> int:
    from typing import get_args

    return get_args(OutRoute).index(route)


# --- r₁ measurement (independent of the code under test) ----------------------------------


def _trig_interp(cut: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Band-limited (trigonometric) interpolation of a sampled 1-D complex cut at fractional
    sample positions. A 1-D cut of the band-limited focal field is band-limited, so this
    resolves the dark ring even when the grid has only a few samples per r₁."""
    n = cut.size
    spectrum = np.fft.fft(cut)
    freqs = np.fft.fftfreq(n)
    return np.exp(2j * np.pi * np.outer(positions, freqs)) @ spectrum / n


def _first_minimum_px(cut: np.ndarray, centre: int, sign: int, per_px: int = 64, chunk: int = 1024) -> float:
    """Distance in samples from ``centre`` to the first intensity minimum walking in ``sign``,
    scanned on the interpolated cut (``per_px`` points per sample) and refined by a parabola."""
    reach = cut.size - 1 - centre if sign > 0 else centre
    t = np.arange(reach * per_px + 1) / per_px
    intensity = np.empty(0)
    for start in range(0, t.size, chunk):
        part = np.abs(_trig_interp(cut, centre + sign * t[start : start + chunk])) ** 2
        intensity = np.concatenate([intensity, part])
        peak = np.maximum.accumulate(intensity)
        inner = np.arange(1, intensity.size - 1)
        is_min = (
            (intensity[inner] < 0.5 * peak[inner])
            & (intensity[inner] < intensity[inner - 1])
            & (intensity[inner] <= intensity[inner + 1])
        )
        if is_min.any():
            i = int(inner[np.argmax(is_min)])
            y0, y1, y2 = intensity[i - 1], intensity[i], intensity[i + 1]
            denom = y0 - 2.0 * y1 + y2
            shift = 0.5 * (y0 - y2) / denom if denom > 0 else 0.0
            return float(t[i] + shift / per_px)
    raise AssertionError("no dark ring found along the cut")


def _airy_radius_um(field: Field) -> float:
    """First dark-ring radius (µm): mean over the ±x and ±y cuts through the chief-ray pixel."""
    assert field.representation != "pupil_dc", "a focal-plane query must return a spatial field"
    u = np.asarray(field.u, dtype=np.complex128)
    ny, nx = u.shape
    cy, cx = ny // 2, nx // 2
    radii = [
        _first_minimum_px(cut, centre, sign) * step_mm * 1e3
        for cut, centre, step_mm in ((u[cy, :], cx, field.dx), (u[:, cx], cy, field.dy))
        for sign in (1, -1)
    ]
    return float(np.mean(radii))


def _assert_rel(measured: float, reference: float, tol_rel: float) -> None:
    assert abs(measured / reference - 1.0) <= tol_rel, (
        f"measured {measured:.5g}, reference {reference:.5g}, "
        f"error {100 * (measured / reference - 1):+.2f} % > ±{100 * tol_rel:.1f} %"
    )


def _criterion_rad(wl_um: float, a_mm: float, z_mm: float) -> float:
    """Residual exact-sphere vs parabola phase k·a⁴/(8z³) in air (plan l.146–147)."""
    return 2.0 * np.pi / (wl_um * 1e-3) * a_mm**4 / (8.0 * z_mm**3)


# --- systems, pipelines and synthetic fields ---------------------------------------------


def _paraxial_lens(f_mm: float, aperture_radius_mm: float, wl_um: float):
    """Object at infinity, PARAXIAL stop lens, image surface in the back focal plane."""
    return build_system(
        [
            make_surface(0, thickness=np.inf),
            paraxial_surface(1, f_mm, f_mm, aperture_radius_mm=aperture_radius_mm, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(wl_um,),
        enpd_mm=2.0 * aperture_radius_mm,
    )


def _image_s_mm(system) -> float:
    """Unfolded s of the image surface vertex: Σ|DISZ| from SURF 1 (D19)."""
    return float(sum(abs(s.thickness) for s in system.surfaces[1:-1]))


def _load_al100200g():
    result = _load("load_zmx")(AL100200G_ZMX)
    assert result.ok, result.message
    return result.system


def _focus_cache(system, source):
    glass = _load("default_glass_provider")()
    pipeline = _load("wave_pipeline")(system, glass, source, GridSpec(), surface_model="ray")
    return pipeline.build_cache()


def _focal_depth_mm() -> float:
    """λ/(2·sin²u′): the axial step at which a perfect focus drops to ≈ 0.81 of its peak."""
    return PHYSICS["lambda_um"] * 1e-3 / (2.0 * PHYSICS["sin_u_prime"] ** 2)


def _converging_sphere(a_mm: float, z_mm: float, wl_um: float) -> tuple[Field, PilotState]:
    """Uniform disc of radius ``a_mm`` on an exact sphere converging to s = z_mm (a2 output
    form), with the uniform-aperture pilot w = a (D4σ/2 of a disc) and R = −z (§2.3(b))."""
    n_grid = GRID_N_DEFAULT
    dx = 2.0 * a_mm / (0.8 * n_grid)  # the disc spans 80 % of the grid
    coords = (np.arange(n_grid) - n_grid // 2) * dx
    x, y = np.meshgrid(coords, coords)
    u = (x**2 + y**2 <= a_mm**2).astype(np.complex64)
    field = Field(u, dx, dx, wl_um, 1.0, 0.0, "sphere_exact", None, (-z_mm, -z_mm), IDENTITY_FRAME)
    q_inv = 1.0 / -z_mm - 1j * (wl_um * 1e-3) / (np.pi * a_mm**2)  # Q⁻¹ = n/R − i·λ0/(π·w²)
    pilot = PilotState(np.diag([1.0 / q_inv, 1.0 / q_inv]), 0.0, 1.0, wl_um, IDENTITY_FRAME)
    return field, pilot


def _pop4_to_focus(a_mm: float, z_mm: float):
    # (a, z) = [ac09.fresnel_consistency] (a_mm, z_mm) for the filled aperture, or
    # ([ac09.slow_aperture].aperture_diameter_mm / 2, [ac09.slow_aperture].z_mm) for the slow one.
    field, pilot = _converging_sphere(a_mm, z_mm, PHYSICS["lambda_um"])
    return _load("propagator.pop4")(field, pilot, z_mm, Medium(1.0, None))


@pytest.fixture(scope="module")
def filled_al100200g():
    """AL100200G filled by an 85 mm plane wave; the image surface is pushed 2 focal depths
    downstream so that the paraxial focus has neighbours on both sides inside ``s_range``."""
    import dataclasses

    system = _load_al100200g()
    s_focus = _image_s_mm(system)
    surfaces = list(system.surfaces)
    last = surfaces[-2]
    surfaces[-2] = dataclasses.replace(last, thickness=last.thickness + 2.0 * _focal_depth_mm())
    system = dataclasses.replace(system, surfaces=tuple(surfaces))
    source = PlaneWaveSource(wl_um=PHYSICS["lambda_um"], diameter_mm=PHYSICS["enpd_mm"])
    return _focus_cache(system, source), s_focus


@pytest.fixture(scope="module")
def paraxial_f10_focus() -> Field:
    lens = _paraxial_lens(PARAXIAL["f_mm"], PARAXIAL["aperture_diameter_mm"] / 2.0, PARAXIAL["lambda_um"])
    source = PlaneWaveSource(wl_um=PARAXIAL["lambda_um"], diameter_mm=PARAXIAL["aperture_diameter_mm"])
    return _focus_cache(lens, source).at(_image_s_mm(lens))


@pytest.fixture(scope="module")
def pop4_filled():
    return _pop4_to_focus(FRESNEL["a_mm"], FRESNEL["z_mm"])


# --- the measurement itself ------------------------------------------------------------------


def test_airy_radius_measurement_resolves_analytic_airy_at_minimum_sampling():
    # Oracle self-check: an analytic Airy amplitude 2·J1(v)/v sampled at exactly
    # [ac09.paraxial].min_px_per_r1 px per r₁ must be measured within [ac09.paraxial].tol_rel.
    from scipy.special import j1, jn_zeros

    r1_um = PARAXIAL["r1_um"]
    dx_mm = r1_um * 1e-3 / PARAXIAL["min_px_per_r1"]
    n = 256
    coords = (np.arange(n) - n // 2) * dx_mm
    x, y = np.meshgrid(coords, coords)
    v = jn_zeros(1, 1)[0] * np.hypot(x, y) / (r1_um * 1e-3)
    amplitude = np.where(v > 0, 2.0 * j1(v) / np.where(v > 0, v, 1.0), 1.0)
    field = Field(
        amplitude.astype(np.complex64),
        dx_mm,
        dx_mm,
        PARAXIAL["lambda_um"],
        1.0,
        0.0,
        "plane",
        None,
        None,
        IDENTITY_FRAME,
    )
    _assert_rel(_airy_radius_um(field), r1_um, PARAXIAL["tol_rel"])


# --- (1) PARAXIAL f/10 -------------------------------------------------------------------------


def test_paraxial_f10_first_dark_ring_is_1p2197_lambda_n(paraxial_f10_focus):
    # [ac09.paraxial].r1_um = 1.2197·λ·N, tol_rel
    _assert_rel(_airy_radius_um(paraxial_f10_focus), PARAXIAL["r1_um"], PARAXIAL["tol_rel"])


def test_paraxial_f10_focus_is_sampled_with_at_least_8_px_per_r1(paraxial_f10_focus):
    # [ac09.paraxial].min_px_per_r1 on both axes, against the reference r₁
    pitch_um = 1e3 * max(paraxial_f10_focus.dx, paraxial_f10_focus.dy)
    assert PARAXIAL["r1_um"] / pitch_um >= PARAXIAL["min_px_per_r1"], f"pitch {pitch_um:.4f} µm"


# --- (2) physics check: AL100200G filled, ray + Debye ---------------------------------------


def _marginal_ray_at_exit():
    """Real trace of the ENPD/2 marginal ray; returns (radial height, sin u′) after SURF 2."""
    system = _load_al100200g()
    glass = _load("default_glass_provider")()
    frames = _load("surface_frames")(system)
    m1 = np.array(frames[1].matrix)
    start = m1 @ np.array([0.0, PHYSICS["enpd_mm"] / 2.0, -1.0, 1.0])
    rays = RayBundle(pos=start[None, :3], dir=m1[:3, 2][None, :], wl_um=PHYSICS["lambda_um"])
    result = _load("trace")(system, rays, glass)
    assert bool(result.valid[0]), f"marginal ray failed at SURF {int(result.fail_surface[0])}"
    m2 = np.array(frames[2].matrix)
    local = m2[:3, :3].T @ (result.pos[2, 0] - m2[:3, 3])  # row k = surface start_surface + k − 1
    direction = m2[:3, :3].T @ result.dir[2, 0]
    return float(np.hypot(local[0], local[1])), float(np.hypot(direction[0], direction[1]))


def test_al100200g_marginal_ray_exit_semidiameter_matches_numerics():
    # [ac09.physics].exit_semidiameter_mm, tol_rel_numerics (deterministic real trace)
    height_mm, _ = _marginal_ray_at_exit()
    _assert_rel(height_mm, PHYSICS["exit_semidiameter_mm"], PHYSICS["tol_rel_numerics"])


def test_al100200g_marginal_ray_sin_u_prime_matches_numerics():
    # [ac09.physics].sin_u_prime (u′ = [ac09.physics].u_prime_deg), tol_rel_numerics
    _, sin_u = _marginal_ray_at_exit()
    _assert_rel(sin_u, PHYSICS["sin_u_prime"], PHYSICS["tol_rel_numerics"])


# --- (2) wavefront RMS: [ac09.physics].wavefront_rms_reference ---------------------------------


def _fixture_prescription() -> dict[int, dict[str, object]]:
    """{surf: {curv, conic, disz, glas, parm}} straight from the AL100200G fixture text (UTF-16 LE BOM)."""
    text = AL100200G_ZMX.read_bytes().decode("utf-16")
    surfs: dict[int, dict[str, object]] = {}
    cur: dict[str, object] | None = None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "SURF":
            cur = surfs.setdefault(int(f[1]), {"curv": 0.0, "conic": 0.0, "disz": 0.0, "glas": None, "parm": {}})
        elif cur is not None and f[0] in ("CURV", "CONI"):
            cur["curv" if f[0] == "CURV" else "conic"] = float(f[1])
        elif cur is not None and f[0] == "DISZ":
            cur["disz"] = np.inf if f[1].upper().startswith("INF") else float(f[1])
        elif cur is not None and f[0] == "GLAS":
            cur["glas"] = f[1]
        elif cur is not None and f[0] == "PARM":
            cur["parm"][int(f[1])] = float(f[2])  # type: ignore[index]
    return surfs


def _n_fixture_glass(name: str, wl_um: float) -> float:
    """Sellmeier (formula 2: n² = 1 + c0 + Σ Bᵢλ²/(λ² − Cᵢ)) of the glass fixture record."""
    import json

    rec = next(r["record"] for r in json.loads(GLASS_FIXTURE.read_text("utf-8")) if r["record"]["name"] == name)
    assert rec["formula"] == "formula 2", rec["formula"]
    c = rec["coefficients"]
    l2 = wl_um * wl_um
    return float(np.sqrt(1.0 + c[0] + sum(c[i] * l2 / (l2 - c[i + 1]) for i in (1, 3, 5))))


def _oracle_meridional_trace(heights: np.ndarray):
    """Independent meridional trace of collimated rays at ``heights`` through AL100200G (EVENASPH
    front, plano back, prescription from the fixture text). Returns global (pos, dir, opl) just after
    SURF 2, with the SURF 1 vertex at the origin and the axis along +z; OPL counts from the z = 0 plane."""
    p = _fixture_prescription()
    s1, s2 = p[1], p[2]
    assert s2["curv"] == 0.0 and s2["glas"] is None, s2
    n = _n_fixture_glass(str(s1["glas"]), PHYSICS["lambda_um"])
    c, k, t = float(s1["curv"]), float(s1["conic"]), float(s1["disz"])
    h = np.asarray(heights, dtype=float)
    root = np.sqrt(1.0 - (1.0 + k) * c * c * h * h)
    z = c * h * h / (1.0 + root)
    slope = c * h / root
    for i, alpha in s1["parm"].items():  # type: ignore[union-attr]
        if 1 <= i <= 8:
            z = z + alpha * h ** (2 * i)
            slope = slope + 2 * i * alpha * h ** (2 * i - 1)
    norm = np.sqrt(1.0 + slope * slope)
    ny, nz = -slope / norm, 1.0 / norm  # surface normal toward +z; the ray comes in along +z
    cos_t = np.sqrt(1.0 - (1.0 - nz * nz) / n**2)
    g = cos_t - nz / n
    dy, dz = g * ny, 1.0 / n + g * nz  # vector Snell, unit direction in the glass
    path = (t - z) / dz
    y2 = h + path * dy
    sin_out = n * dy  # plano exit into air
    zeros = np.zeros_like(h)
    pos = np.stack([zeros, y2, np.full_like(h, t)], axis=1)
    direction = np.stack([zeros, sin_out, np.sqrt(1.0 - sin_out**2)], axis=1)
    return pos, direction, z + n * path


def _axis_crossing(pos: np.ndarray, direction: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Point on the axis line ``origin + s·axis`` where a meridional ray (pos, direction) crosses it."""
    rel = pos - origin
    perp_p = rel - np.dot(rel, axis) * axis
    perp_d = direction - np.dot(direction, axis) * axis
    t = -np.dot(perp_p, perp_d) / np.dot(perp_d, perp_d)
    return origin + np.dot(rel + t * direction, axis) * axis


def _opd_rms_waves(heights, pos, direction, opl, focus, vertex) -> float:
    """[ac09.physics].wavefront_rms_reference: OPL from the rays (in air after the exit surface) to the
    reference sphere centred at the paraxial ``focus`` through the exit-surface ``vertex``; RMS over the
    uniformly filled pupil (annulus weight h for a meridional fan), piston removed only. In waves."""
    radius = float(np.linalg.norm(focus - vertex))
    d = pos - focus
    b = np.sum(d * direction, axis=1)
    c = np.sum(d * d, axis=1) - radius**2
    path = opl + (-b - np.sqrt(b * b - c))  # first crossing of the sphere, downstream of the exit plane
    w = np.asarray(heights, dtype=float) / np.sum(heights)
    mean = np.sum(w * path)
    return float(np.sqrt(np.sum(w * (path - mean) ** 2)) / (PHYSICS["lambda_um"] * 1e-3))


def _fan_heights() -> np.ndarray:
    """Paraxial ray first, then RMS_FAN_RAYS annulus mid-heights over the filled radius ENPD/2."""
    a = PHYSICS["enpd_mm"] / 2.0
    fan = (np.arange(RMS_FAN_RAYS) + 0.5) / RMS_FAN_RAYS * a
    return np.concatenate([[PARAXIAL_RAY_FRACTION * a], fan])


def _rms_from_fan(heights, pos, direction, opl, origin, axis) -> float:
    focus = _axis_crossing(pos[0], direction[0], origin, axis)
    return _opd_rms_waves(heights[1:], pos[1:], direction[1:], opl[1:], focus, origin)


def test_oracle_marginal_ray_reproduces_the_frozen_exit_numerics():
    # Oracle self-check of the in-test trace: [ac09.physics].exit_semidiameter_mm and sin_u_prime, tol_rel_numerics
    pos, direction, _ = _oracle_meridional_trace(np.array([PHYSICS["enpd_mm"] / 2.0]))
    _assert_rel(float(pos[0, 1]), PHYSICS["exit_semidiameter_mm"], PHYSICS["tol_rel_numerics"])
    _assert_rel(-float(direction[0, 1]), PHYSICS["sin_u_prime"], PHYSICS["tol_rel_numerics"])


def test_oracle_wavefront_rms_reproduces_the_frozen_numerics_value():
    # Oracle self-check of the RMS definition: the in-test trace gives [ac09.physics].wavefront_rms_waves
    # (two significant digits; reproduction tolerance [ac09.physics].tol_rel) and stays below the maximum.
    heights = _fan_heights()
    pos, direction, opl = _oracle_meridional_trace(heights)
    t = float(_fixture_prescription()[1]["disz"])
    rms = _rms_from_fan(heights, pos, direction, opl, np.array([0.0, 0.0, t]), np.array([0.0, 0.0, 1.0]))
    _assert_rel(rms, PHYSICS["wavefront_rms_waves"], PHYSICS["tol_rel"])
    assert rms <= PHYSICS["max_wavefront_rms_waves"]


def test_al100200g_traced_wavefront_rms_is_below_the_numerics_maximum():
    # [ac09.physics].max_wavefront_rms_waves, definition [ac09.physics].wavefront_rms_reference
    heights = _fan_heights()
    system = _load_al100200g()
    glass = _load("default_glass_provider")()
    frames = _load("surface_frames")(system)
    m1, m2 = np.array(frames[1].matrix), np.array(frames[2].matrix)
    starts = (m1 @ np.stack([np.zeros_like(heights), heights, -np.ones_like(heights), np.ones_like(heights)]))[:3].T
    rays = RayBundle(pos=starts, dir=np.tile(m1[:3, 2], (heights.size, 1)), wl_um=PHYSICS["lambda_um"])
    result = _load("trace")(system, rays, glass)
    assert bool(np.all(result.valid)), f"fan rays failed at SURF {set(result.fail_surface[~result.valid].tolist())}"
    # row k = surface start_surface + k − 1: row 2 is just after SURF 2, in air
    rms = _rms_from_fan(heights, result.pos[2], result.dir[2], result.opl[2], m2[:3, 3], m2[:3, 2])
    assert rms <= PHYSICS["max_wavefront_rms_waves"], f"wavefront RMS {rms:.4f} λ"


def test_al100200g_filled_aperture_airy_radius_is_the_sin_based_value(filled_al100200g):
    # [ac09.physics].r1_um = 3.8317/(k·sin u′), tol_rel (numerics spread: numerics_spread_um)
    cache, s_focus = filled_al100200g
    _assert_rel(_airy_radius_um(cache.at(s_focus)), PHYSICS["r1_um"], PHYSICS["tol_rel"])


def test_al100200g_best_focus_is_the_paraxial_focus(filled_al100200g):
    # Numerics: best focus = paraxial focus. One focal depth λ/(2·sin²u′) to either side the
    # peak irradiance must be lower than at the paraxial focus (≈ 0.81 for a perfect focus).
    cache, s_focus = filled_al100200g
    depth = _focal_depth_mm()
    peak = {ds: float(np.max(np.abs(cache.at(s_focus + ds).u) ** 2)) for ds in (-depth, 0.0, depth)}
    assert peak[0.0] > max(peak[-depth], peak[depth]), peak


# --- (2) Debye trigger: k·a⁴/(8z³) ≈ 637 rad -------------------------------------------------


def test_debye_criterion_oracle_for_filled_aperture_is_637_rad_and_above_threshold():
    # [ac09.physics].debye_criterion_rad from a, z of [ac09.fresnel_consistency]; tol_rel_criterion
    criterion = _criterion_rad(PHYSICS["lambda_um"], FRESNEL["a_mm"], FRESNEL["z_mm"])
    _assert_rel(criterion, PHYSICS["debye_criterion_rad"], PHYSICS["tol_rel_criterion"])
    assert criterion > DEBYE_THRESHOLD_RAD


def test_fresnel_criterion_oracle_for_slow_aperture_is_below_threshold():
    # [ac09.slow_aperture].fresnel_criterion_rad with a = diameter/2, z = [ac09.slow_aperture].z_mm; same
    # first-order criterion tolerance [ac09.physics].tol_rel_criterion
    criterion = _criterion_rad(SLOW["lambda_um"], SLOW["aperture_diameter_mm"] / 2.0, SLOW["z_mm"])
    _assert_rel(criterion, SLOW["fresnel_criterion_rad"], PHYSICS["tol_rel_criterion"])
    assert criterion < DEBYE_THRESHOLD_RAD


def test_pop4_reports_the_637_rad_debye_criterion_for_the_filled_aperture(pop4_filled):
    # diagnostics["debye_criterion_rad"] ≈ [ac09.physics].debye_criterion_rad; tol_rel_criterion
    criterion = pop4_filled.diagnostics["debye_criterion_rad"]
    _assert_rel(criterion, PHYSICS["debye_criterion_rad"], PHYSICS["tol_rel_criterion"])


def test_pop4_routes_the_filled_aperture_focus_segment_to_debye(pop4_filled):
    # k·a⁴/(8z³) ≈ 637 rad > DEBYE_THRESHOLD_RAD -> route "debye"
    assert round(pop4_filled.diagnostics["route"]) == _route_index("debye")


def test_pop4_debye_focus_of_a_filled_exact_sphere_has_the_sin_based_airy_radius(pop4_filled):
    # Same geometry as the physics check without the lens: [ac09.physics].r1_um, tol_rel
    assert pop4_filled.field.s_mm == pytest.approx(FRESNEL["z_mm"])
    _assert_rel(_airy_radius_um(pop4_filled.field), PHYSICS["r1_um"], PHYSICS["tol_rel"])


def test_pop4_routes_the_slow_aperture_focus_segment_to_fresnel():
    # ≈ [ac09.slow_aperture].fresnel_criterion_rad (0.14) < DEBYE_THRESHOLD_RAD -> route "fresnel"
    result = _pop4_to_focus(SLOW["aperture_diameter_mm"] / 2.0, SLOW["z_mm"])
    assert round(result.diagnostics["route"]) == _route_index("fresnel")


# --- (3) implementation consistency: PARAXIAL parabolic phase, Fresnel path -----------------


@pytest.fixture(scope="module")
def paraxial_parabolic_focus() -> Field:
    lens = _paraxial_lens(FRESNEL["z_mm"], FRESNEL["a_mm"], FRESNEL["lambda_um"])
    source = PlaneWaveSource(wl_um=FRESNEL["lambda_um"], diameter_mm=2.0 * FRESNEL["a_mm"])
    return _focus_cache(lens, source).at(_image_s_mm(lens))


def _fresnel_and_debye_r1_um() -> tuple[float, float]:
    """r₁ of a uniformly filled a, z ([ac09.fresnel_consistency]): Fresnel 0.6098·λ·z/a, and the Debye
    (sin-based) 0.6098·λ/sin u with sin u = a/√(a² + z²), which is √(1 + (a/z)²) ≈ 1.024 × larger."""
    from scipy.special import jn_zeros

    a, z, wl_um = FRESNEL["a_mm"], FRESNEL["z_mm"], FRESNEL["lambda_um"]
    fresnel = jn_zeros(1, 1)[0] / (2.0 * np.pi) * wl_um * z / a
    return float(fresnel), float(fresnel * np.sqrt(1.0 + (a / z) ** 2))


def test_fresnel_and_debye_r1_oracles_reproduce_the_frozen_values():
    # Oracle self-check: Fresnel = [ac09.fresnel_consistency].r1_um, Debye = [ac09.physics].r1_um (each
    # its own tol_rel), and the Debye value lies outside the Fresnel band.
    fresnel_um, debye_um = _fresnel_and_debye_r1_um()
    _assert_rel(fresnel_um, FRESNEL["r1_um"], FRESNEL["tol_rel"])
    _assert_rel(debye_um, PHYSICS["r1_um"], PHYSICS["tol_rel"])
    assert debye_um / FRESNEL["r1_um"] - 1.0 > FRESNEL["tol_rel"]


def test_paraxial_parabolic_phase_at_al100200g_geometry_gives_the_fresnel_value(paraxial_parabolic_focus):
    # [ac09.fresnel_consistency].r1_um = 0.6098·λ·z/a, tol_rel. The Debye answer (1.517 µm) lies only
    # 0.36 % outside this ±2 % band; the next test separates the two routes with a symmetric margin.
    _assert_rel(_airy_radius_um(paraxial_parabolic_focus), FRESNEL["r1_um"], FRESNEL["tol_rel"])


def test_paraxial_parabolic_phase_focus_is_nearer_the_fresnel_than_the_debye_radius(paraxial_parabolic_focus):
    # PARAXIAL must stay on the Fresnel route: r₁ is closer to 0.6098·λ·z/a than to the sin-based value,
    # i.e. below their midpoint, a ±1.2 % margin to either answer instead of 0.36 %.
    fresnel_um, debye_um = _fresnel_and_debye_r1_um()
    r1 = _airy_radius_um(paraxial_parabolic_focus)
    assert abs(r1 - fresnel_um) < abs(r1 - debye_um), f"r₁ {r1:.5g} µm: Fresnel {fresnel_um:.5g}, Debye {debye_um:.5g}"


# --- (4) slow aperture: AL100200G with a 10 mm beam ------------------------------------------


def test_al100200g_slow_aperture_airy_radius_is_1p2197_lambda_f_over_d():
    # [ac09.slow_aperture].r1_um = 1.2197·λ·f/D with f = f_mm, D = aperture_diameter_mm; tol_rel
    system = _load_al100200g()
    source = PlaneWaveSource(wl_um=SLOW["lambda_um"], diameter_mm=SLOW["aperture_diameter_mm"])
    focus = _focus_cache(system, source).at(_image_s_mm(system))
    _assert_rel(_airy_radius_um(focus), SLOW["r1_um"], SLOW["tol_rel"])
