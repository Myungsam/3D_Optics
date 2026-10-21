"""AC-10: power conservation of the propagators and of the surface-by-surface pipeline (plan l.796).

Power is ``P = Σ|U|²·dx·dy`` on each plane's own grid (plan l.796), so it is independent of the field
representation (``plane`` or ``sphere_quad`` only changes the phase) and stays comparable when a Fresnel
step changes ``dx`` (§2.3(b) "에너지 정규화": amplitude × dx_in/dx_out, Parseval).

Everything under test is resolved through ENTRYPOINTS: ``propagator.{asm,fresnel1,fresnel2,pop4}`` (module
level ``Propagator`` instances with default options, pad 2 per F-asm-9), ``wave_pipeline`` + ``load_zmx`` +
``default_glass_provider`` for LA1131, and ``aperture_mask`` for the anti-aliased aperture.

1. Free space, d ∈ [ac10].free_space_distances_mm, Gaussian w0 = [ac10].free_space_w0_mm at
   λ = [ac10].free_space_lambda_um (zR = π·w0²/λ ≈ 4.96 m), for every [ac10].free_space_methods entry:
   ASM (in→in from the waist), Fresnel (single step from the waist; two-step sphere→waist→sphere out→out)
   and the POP 4 cases through ``pop4``. The input plane is placed relative to the waist so the segment
   is the requested case: in→in starts at the waist, in→out at zR − d/2, out→in at −zR − d/2, out→out at
   2·zR. |ΔP/P| ≤ [ac10].tol_rel_power.
2. LA1131 surface by surface (w = [ac10].la1131_w_mm, waist on the SURF 1 vertex): P at a plane in every
   segment (before, inside, after the lens) and at the image surface equals the source-plane P times the
   analytic aperture transmission of the apertures already passed (≈ 1 at w = 2 mm), ≤ tol, for every
   SurfaceModel.
3. Clipped beam (w = [ac10].clipped_w_mm) on LA1131's circular FLAP (a read from the ZMX): the measured
   loss fraction equals the analytic ``exp(−2a²/w²)`` ([ac10].clip_loss_formula) within
   [ac10.clip].tol_rel_loss (relative to the loss, not to P_in: the loss is only ≈ 0.65 % of P_in, below
   the 1 % power tolerance, so a power-balance check cannot tell a clipped beam from an unclipped one).
   Checked directly on the anti-aliased mask and inside the lens (only SURF 1 has clipped there), where
   the pipeline is compared with the same system without apertures; the mask has fractional edge pixels.
4. Fresnel steps that change dx (fresnel1, fresnel2, and the POP in→out / out→in grid changes) conserve P.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import (
    APERTURE_SUPERSAMPLE,
    FIELD_DTYPE,
    GRID_N_DEFAULT,
    Field,
    GridSpec,
    Medium,
    PilotState,
    PopCase,
    SurfaceModel,
    pilot_from_waist,
)

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac10"]

TOL = C["tol_rel_power"]  # ac10.tol_rel_power (|ΔP/P|)
TOL_LOSS = C["clip"]["tol_rel_loss"]  # ac10.clip.tol_rel_loss (|loss_meas/loss_analytic − 1|)
WL_UM = C["free_space_lambda_um"]  # ac10.free_space_lambda_um
W0_MM = C["free_space_w0_mm"]  # ac10.free_space_w0_mm
DISTANCES_MM = C["free_space_distances_mm"]  # ac10.free_space_distances_mm
LA1131_W_MM = C["la1131_w_mm"]  # ac10.la1131_w_mm
CLIPPED_W_MM = C["clipped_w_mm"]  # ac10.clipped_w_mm

POP_CASES: tuple[str, ...] = PopCase.__args__  # Literal members, in contract order
SURFACE_MODELS: tuple[str, ...] = SurfaceModel.__args__

_WL_MM = WL_UM * 1e-3
_K0 = 2.0 * np.pi / _WL_MM
_ZR_MM = np.pi * W0_MM**2 / _WL_MM  # free space, n = 1
_AIR = Medium(1.0, None)

# Test grids (design inputs, not tolerances). The window is ±WINDOW_W beam radii of the wider end of the
# segment, so the Gaussian tail outside it is ~exp(−2·WINDOW_W²) and cannot move P by a measurable amount.
WINDOW_W = 4.0
# Single-step Fresnel from the waist: the pad-2 output window is λ·d/(2·dx_in), so L_in·L_out = N·λ·d/2.
# N = 1024 keeps both windows ≥ ±2 w at d = 100 mm (tail per axis erfc(2√2) ≈ 6e-5). Test 1 uses the
# balanced dx_in = √(λ·d/(2N)) (L_in = L_out, dx unchanged at pad 2); test 4 the ±WINDOW_W·w input window,
# which makes dx_out ≠ dx_in.
N_FRESNEL1 = 1024

# [ac10].free_space_methods -> (entry point, POP case of the segment). A method missing here fails collection.
_METHOD_ROUTES: dict[str, list[tuple[str, str]]] = {
    "ASM": [("propagator.asm", "in_in")],
    "Fresnel": [("propagator.fresnel1", "in_in"), ("propagator.fresnel2", "out_out")],
    "pop_4case": [("propagator.pop4", case) for case in POP_CASES],
}
FREE_SPACE_ROUTES = [(m, key, case) for m in C["free_space_methods"] for key, case in _METHOD_ROUTES[m]]
_ROUTE_IDS = [f"{m}-{key.split('.')[1]}-{case}" for m, key, case in FREE_SPACE_ROUTES]

# Steps whose output grid differs from the input grid (plan §2.3(b) POP table "격자" column).
DX_CHANGE_ROUTES = [  # (entry point, POP case, N)
    ("propagator.fresnel1", "in_in", N_FRESNEL1),
    ("propagator.fresnel2", "out_out", GRID_N_DEFAULT),  # sphere→waist→sphere, dx follows the beam
    ("propagator.pop4", "in_out", GRID_N_DEFAULT),  # dx_out = λ_m·Δs/L_in
    ("propagator.pop4", "out_in", GRID_N_DEFAULT),  # waist-plane dx
]


def _resolve(key: str):
    import importlib

    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _power(field: Field) -> float:
    """P = Σ|U|²·dx·dy (plan l.796)."""
    return float(np.sum(np.abs(field.u) ** 2, dtype=np.float64)) * field.dx * field.dy


def _rel_err(measured: float, expected: float) -> float:
    return abs(measured / expected - 1.0)


# --- free-space Gaussian inputs -----------------------------------------------------------------------------


def _w_at(z_mm: float) -> float:
    return W0_MM * float(np.sqrt(1.0 + (z_mm / _ZR_MM) ** 2))


def _side(z_mm: float) -> str:
    """POP side of a plane at z = s − s_waist (D8: in iff |z| ≤ zR)."""
    return "in" if abs(z_mm) <= _ZR_MM else "out"


def _start_z(case: str, d_mm: float) -> float:
    """Input plane z = s − s_waist that makes the segment [z, z + d] the requested POP case."""
    z0 = {"in_in": 0.0, "in_out": _ZR_MM - d_mm / 2, "out_in": -_ZR_MM - d_mm / 2, "out_out": 2.0 * _ZR_MM}[case]
    assert f"{_side(z0)}_{_side(z0 + d_mm)}" == case, "test setup does not produce the requested POP case"
    return z0


def _gaussian(z0_mm: float, n_grid: int, dx_mm: float) -> tuple[Field, PilotState]:
    """Analytic TEM00 field at z0 from its waist (waist at s = 0) and the matching pilot.

    ``in`` planes are ``plane`` fields carrying the full phase exp(−i·k0/2·r²·Q⁻¹); ``out`` planes are
    ``sphere_quad`` against the pilot Q, so the residual is the real envelope exp(+k0/2·r²·Im Q⁻¹).
    """
    pilot = pilot_from_waist((W0_MM, W0_MM), (0.0, 0.0), z0_mm, 1.0, WL_UM, IDENTITY_FRAME)
    q_inv = 1.0 / complex(pilot.Q[0, 0])
    c = (np.arange(n_grid) - n_grid // 2) * dx_mm
    r2 = c[None, :] ** 2 + c[:, None] ** 2
    if _side(z0_mm) == "in":
        u = np.exp(-0.5j * _K0 * r2 * q_inv)
        rep, ref_q = "plane", None
    else:
        u = np.exp(0.5 * _K0 * r2 * q_inv.imag)
        rep, ref_q = "sphere_quad", np.asarray(pilot.Q)
    field = Field(
        u=u.astype(FIELD_DTYPE),
        dx=dx_mm,
        dy=dx_mm,
        wl0_um=WL_UM,
        n=1.0,
        s_mm=z0_mm,
        representation=rep,
        ref_Q=ref_q,
        ref_R=None,
        frame=IDENTITY_FRAME,
    )
    return field, pilot


def _windowed_input(case: str, d_mm: float, n_grid: int = GRID_N_DEFAULT) -> tuple[Field, PilotState]:
    """N samples over ±WINDOW_W·max(w(z0), w(z0 + d))."""
    z0 = _start_z(case, d_mm)
    half = WINDOW_W * max(_w_at(z0), _w_at(z0 + d_mm))
    return _gaussian(z0, n_grid, 2.0 * half / n_grid)


def _free_space_input(key: str, case: str, d_mm: float) -> tuple[Field, PilotState]:
    if key == "propagator.fresnel1":
        dx = float(np.sqrt(_WL_MM * d_mm / (2 * N_FRESNEL1)))
        return _gaussian(_start_z(case, d_mm), N_FRESNEL1, dx)
    return _windowed_input(case, d_mm)


# --- LA1131 pipeline ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def la1131():
    result = _resolve("load_zmx")(_DATA / "zmx" / "LA1131.zmx")
    assert result.ok, result.message
    return result.system


def _vertex_s(system) -> list[float]:
    """D19 vertex s of SURF 1..last: 0 at SURF 1, then Σ|DISZ| (on-axis system, unfolded)."""
    s = [0.0]
    for surf in system.surfaces[1:-1]:
        s.append(s[-1] + abs(surf.thickness))
    return s


def _clear_radius(surface) -> float:
    """Radius a of the surface's single circular clear aperture (FLAP/CLAP without inner radius, D20)."""
    circ = [ap for ap in surface.apertures if ap.kind == "circ" and not ap.obscuration and ap.r_min == 0.0]
    assert len(circ) == 1, f"SURF {surface.index}: expected one circular clear aperture, got {surface.apertures}"
    return circ[0].a


def _aperture_transmission(system, w_mm: float, s_mm: float) -> float:
    """Π(1 − exp(−2a²/w²)) over the circular apertures whose vertex lies before ``s_mm``.

    The waist sits on the SURF 1 vertex and LA1131 converges the beam, so w at either lens surface is ≤ the
    source w: using the source w bounds the aperture loss from above.
    """
    t = 1.0
    for surf, s_v in zip(system.surfaces[1:], _vertex_s(system), strict=True):
        if s_v < s_mm and surf.apertures:
            t *= 1.0 - float(np.exp(-2.0 * _clear_radius(surf) ** 2 / w_mm**2))
    return t


def _build_cache(system, w_mm: float, surface_model: str):
    glass = _resolve("default_glass_provider")()
    source = LaserSource(WL_UM, (w_mm, w_mm), 0.0, (1.0, 1.0))
    pipeline = _resolve("wave_pipeline")(system, glass, source, GridSpec(pad=2), surface_model=surface_model)
    return pipeline.build_cache(preview=False)


def _probe_planes(system, s_range: tuple[float, float]) -> list[float]:
    """Midpoint of every segment between the source plane, the vertices and the end, plus the end itself."""
    s0, s1 = s_range
    edges = sorted({s0, s1, *(s for s in _vertex_s(system) if s0 < s < s1)})
    return [0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:], strict=True)] + [s1]


def _lens_interior_s(system) -> float:
    s = _vertex_s(system)
    return 0.5 * (s[0] + s[1])


# --- 1. free-space propagation ------------------------------------------------------------------------------


@pytest.mark.ac("AC-10")
@pytest.mark.wip
@pytest.mark.parametrize("d_mm", DISTANCES_MM, ids=[f"{d:g}mm" for d in DISTANCES_MM])
@pytest.mark.parametrize(("method", "key", "case"), FREE_SPACE_ROUTES, ids=_ROUTE_IDS)
def test_free_space_gaussian_power_conserved(method, key, case, d_mm):
    field, pilot = _free_space_input(key, case, d_mm)
    result = _resolve(key)(field, pilot, d_mm, _AIR)
    assert result.field.s_mm == pytest.approx(field.s_mm + d_mm)  # the segment was actually traversed
    assert _rel_err(_power(result.field), _power(field)) <= TOL


@pytest.mark.ac("AC-10")
@pytest.mark.wip
@pytest.mark.parametrize("d_mm", DISTANCES_MM, ids=[f"{d:g}mm" for d in DISTANCES_MM])
@pytest.mark.parametrize("case", POP_CASES)
def test_pop4_reports_the_case_of_the_segment(case, d_mm):
    field, pilot = _windowed_input(case, d_mm)
    result = _resolve("propagator.pop4")(field, pilot, d_mm, _AIR)
    assert POP_CASES[int(result.diagnostics["pop_case"])] == case


# --- 2. LA1131 surface by surface ---------------------------------------------------------------------------


@pytest.mark.ac("AC-10")
@pytest.mark.wip
@pytest.mark.parametrize("surface_model", SURFACE_MODELS)
def test_la1131_surface_by_surface_power_conserved_apart_from_aperture_loss(la1131, surface_model):
    cache = _build_cache(la1131, LA1131_W_MM, surface_model)
    s_range = cache.s_range()
    p_in = _power(cache.at(s_range[0]))
    errors = {
        s: _rel_err(_power(cache.at(s)), p_in * _aperture_transmission(la1131, LA1131_W_MM, s))
        for s in _probe_planes(la1131, s_range)
    }
    assert max(errors.values()) <= TOL, errors


# --- 3. clipped beam on the anti-aliased aperture -----------------------------------------------------------


def _clip_loss(a_mm: float, w_mm: float) -> float:
    """Analytic power fraction outside radius a of a TEM00 beam of radius w (ac10.clip_loss_formula)."""
    return float(np.exp(-2.0 * a_mm**2 / w_mm**2))


def _loss_ratio_error(p_clipped: float, p_unclipped: float, a_mm: float, w_mm: float) -> float:
    """|loss_meas/loss_analytic − 1| with loss_meas = 1 − P_clipped/P_unclipped ([ac10.clip].tol_rel_loss)."""
    return abs((1.0 - p_clipped / p_unclipped) / _clip_loss(a_mm, w_mm) - 1.0)


def _without_apertures(system):
    import dataclasses

    surfaces = tuple(dataclasses.replace(s, apertures=()) for s in system.surfaces)
    return dataclasses.replace(system, surfaces=surfaces)


def _fixture_flap_radius(surface: int) -> float:
    """FLAP outer radius of ``surface`` read from the LA1131 fixture text (no loader, for the oracle checks)."""
    current = None
    for line in (_DATA / "zmx" / "LA1131.zmx").read_text(encoding="ascii").splitlines():
        f = line.split()
        if f and f[0] == "SURF":
            current = int(f[1])
        elif f and f[0] == "FLAP" and current == surface:
            return float(f[2])
    raise AssertionError(f"LA1131 fixture has no FLAP on SURF {surface}")


def _test_grid(w_mm: float):
    """(x, y, dx) of an N = GRID_N_DEFAULT grid over ±WINDOW_W·w."""
    dx = 2.0 * WINDOW_W * w_mm / GRID_N_DEFAULT
    c = (np.arange(GRID_N_DEFAULT) - GRID_N_DEFAULT // 2) * dx
    x, y = np.meshgrid(c, c)
    return x, y, dx


def _disc_coverage(a_mm: float, x: np.ndarray, y: np.ndarray, dx: float) -> np.ndarray:
    """In-test anti-aliased disc: fraction of the APERTURE_SUPERSAMPLE² sub-samples of each pixel with r ≤ a."""
    offsets = ((np.arange(APERTURE_SUPERSAMPLE) + 0.5) / APERTURE_SUPERSAMPLE - 0.5) * dx
    inside = sum(np.hypot(x + ox, y + oy) <= a_mm for ox in offsets for oy in offsets)
    return inside / APERTURE_SUPERSAMPLE**2


@pytest.mark.ac("AC-10")
@pytest.mark.wip
def test_clip_loss_is_below_the_power_tolerance_so_only_the_loss_ratio_detects_clipping():
    # Premise of the loss-ratio checks below: an unclipped beam would pass a |ΔP/P| <= tol_rel_power balance.
    assert _clip_loss(_fixture_flap_radius(1), CLIPPED_W_MM) < TOL


@pytest.mark.ac("AC-10")
@pytest.mark.wip
def test_clip_loss_oracle_on_the_test_grid_matches_the_analytic_loss():
    # Oracle self-check: an in-test anti-aliased disc on the test grid reproduces exp(−2a²/w²) within
    # [ac10.clip].tol_rel_loss, so the grid and window cannot be what fails the aperture_mask test.
    a = _fixture_flap_radius(1)
    x, y, dx = _test_grid(CLIPPED_W_MM)
    u = np.exp(-(x**2 + y**2) / CLIPPED_W_MM**2)
    mask = _disc_coverage(a, x, y, dx)
    assert _loss_ratio_error(float(np.sum((mask * u) ** 2)), float(np.sum(u**2)), a, CLIPPED_W_MM) <= TOL_LOSS


@pytest.mark.ac("AC-10")
@pytest.mark.wip
@pytest.mark.parametrize("surface_model", SURFACE_MODELS)
def test_la1131_clipped_beam_loss_matches_analytic_truncation_loss(la1131, surface_model):
    # The reference is the same system with every aperture removed, run through the same pipeline: resampling,
    # padding and window losses are common to both runs and cancel in P_clipped/P_unclipped, so the ratio
    # isolates the loss of SURF 1's aperture. That loss (≈ 0.65 % of P_in) is held to [ac10.clip].tol_rel_loss
    # of itself; a missing aperture, a 2a aperture or clipping at a later plane all give ≈ 0 loss here.
    a = _clear_radius(la1131.surfaces[1])
    s = _lens_interior_s(la1131)  # only SURF 1's aperture has acted here
    clipped = _build_cache(la1131, CLIPPED_W_MM, surface_model)
    unclipped = _build_cache(_without_apertures(la1131), CLIPPED_W_MM, surface_model)
    assert _loss_ratio_error(_power(clipped.at(s)), _power(unclipped.at(s)), a, CLIPPED_W_MM) <= TOL_LOSS


def _mask_on_gaussian(surface, w_mm: float):
    """(mask, Gaussian field amplitude) on the test grid."""
    x, y, dx = _test_grid(w_mm)
    mask = np.asarray(_resolve("aperture_mask")(surface, x, y, dx, dx, APERTURE_SUPERSAMPLE), dtype=np.float64)
    return mask, np.exp(-(x**2 + y**2) / w_mm**2)


@pytest.mark.ac("AC-10")
@pytest.mark.wip
def test_antialiased_aperture_mask_loss_matches_analytic_truncation_loss(la1131):
    surface = la1131.surfaces[1]
    a = _clear_radius(surface)
    mask, u = _mask_on_gaussian(surface, CLIPPED_W_MM)
    p_after, p_in = float(np.sum((mask * u) ** 2)), float(np.sum(u**2))
    assert _loss_ratio_error(p_after, p_in, a, CLIPPED_W_MM) <= TOL_LOSS


@pytest.mark.ac("AC-10")
@pytest.mark.wip
def test_aperture_mask_is_antialiased_on_the_rim(la1131):
    # ac10.aperture = "anti-aliased": rim pixels carry fractional area coverage, not 0/1
    mask, _ = _mask_on_gaussian(la1131.surfaces[1], CLIPPED_W_MM)
    assert np.all((mask >= 0.0) & (mask <= 1.0))
    assert np.count_nonzero((mask > 0.0) & (mask < 1.0)) > 0


# --- 4. Fresnel steps that change dx ------------------------------------------------------------------------


@pytest.mark.ac("AC-10")
@pytest.mark.wip
@pytest.mark.parametrize("d_mm", DISTANCES_MM, ids=[f"{d:g}mm" for d in DISTANCES_MM])
@pytest.mark.parametrize(
    ("key", "case", "n_grid"), DX_CHANGE_ROUTES, ids=[f"{k.split('.')[1]}-{c}" for k, c, _ in DX_CHANGE_ROUTES]
)
def test_fresnel_step_that_changes_dx_renormalises_power(key, case, n_grid, d_mm):
    field, pilot = _windowed_input(case, d_mm, n_grid)
    result = _resolve(key)(field, pilot, d_mm, _AIR)
    assert result.field.dx != pytest.approx(field.dx)  # the step really resampled
    assert _rel_err(_power(result.field), _power(field)) <= TOL
