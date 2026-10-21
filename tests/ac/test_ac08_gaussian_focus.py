"""AC-8: focused Gaussian waist from the wave pipeline vs the analytic Gaussian-q oracle (plan l.784).

Everything under test is resolved through ENTRYPOINTS: ``wave_pipeline`` (WavePipelineFactory) builds the
FieldCache for a LaserSource, and ``second_moment_radius`` (wave/metrics, ISO 11146) measures the (x, y)
radius of ``cache.at(s)``. ``load_zmx`` and ``default_glass_provider`` supply the system and glass.

Oracle (inside the test, no implementation import): a collimated TEM00 beam with waist w at s = 0 meets a thin
focusing element of focal length f after a path z_in. With q = z_in + i·zR_in (zR_in = π·w²/λ) and
1/q′ = 1/q − 1/f, the new waist lies d = −Re(q′) after the element with zR′ = Im(q′), w0′ = √(λ·zR′/π) and
w(Δ) = w0′·√(1 + (Δ/zR′)²). For zR_in ≫ f this is w0′ = λf/(πw) at d = f.

1. PARAXIAL thin lens (ac08.paraxial): f = 100 mm, w = 1 mm, λ = 0.6328 µm -> 20.14 µm; also f = 50 mm, w = 2 mm,
   whose oracle value is λf/(πw) = 5.035 µm (the frozen 20.14 µm belongs to the first case only).
2. MPD124-M01 45° OAP (ac08.MPD124), surface_model "ray": collimated w = 2 mm parallel to the parent axis,
   λ = 0.55 µm. The focusing length is RFL = 2·f_p/(1 + cos 45°) = 50.8 mm, giving 4.447 µm in x (sagittal) and
   y (tangential, the fold plane is y-z). The parent focal length f_p = 43.36 mm is a trap (3.796 µm, −15 %).
   The focus is NOT on the Fresnel side: the criterion k·a⁴/(8z³) must use the field support a ≈ 2w
   ([ac08.MPD124].field_support_over_w), which gives ≈ 2.79 rad > 0.5 (the 1/e² radius a = w gives 0.17 and
   wrongly suggests Fresnel). An in-test Fresnel transfer of the exact focusing sphere confirms it: the ISO
   radius comes out ≈ 9 % too large, outside tol_rel. The route name is not part of the contract, so only the
   oracle facts and the resulting waist are asserted.
3. D18 sign check: a converging element must focus downstream at +f (+RFL), not upstream. The radius must be
   minimal at the oracle waist and grow to √2·w0′ one Rayleigh range away.

The MPD124 focus lies on the image surface (SURF 4, the parent focus). By the parabola's equal-path property the
unfolded chief path from the SURF 1 vertex to the focus equals Σ|DISZ| (76.2 + 43.36 = 119.56 mm), which is the
image surface's vertex s under D19; the chief ray meets the mirror RFL before that.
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
from optray.contracts.wave_types import DEBYE_THRESHOLD_RAD, FRESNEL_VALIDITY_MAX_RAD, GridSpec
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac08"]

P = C["paraxial"]  # ac08.paraxial
M = C["MPD124"]  # ac08.MPD124
TOL = C["tol_rel"]  # ac08.tol_rel (ISO 11146 radius, relative)

_PARAXIAL_CASES = list(zip(P["cases_f_mm"], P["cases_w_mm"], strict=True))
_PARAXIAL_IDS = [f"f{f:g}_w{w:g}" for f, w in _PARAXIAL_CASES]
# ac08.paraxial.w0_um is the f = cases_f_mm[0], w = cases_w_mm[0] value (plan l.784)
_PARAXIAL_REF_CASE = _PARAXIAL_CASES[0]
# MPD124 fold plane is y-z (SCBD decentre in y, COORDBRK tilt about x): x is sagittal, y tangential
_MPD124_AXES = [("x", M["numerics_w0_sagittal_um"]), ("y", M["numerics_w0_tangential_um"])]
_AXIS = {"x": 0, "y": 1}
# In-test single-FFT Fresnel transfer to the MPD124 focus (design inputs, not tolerances): N samples over a
# window of ±FRESNEL_CHECK_HALF_W input radii; the focal pitch λ·RFL/L is then ≈ 0.87 µm, ≈ 5 px per w0′.
FRESNEL_CHECK_N = 2048
FRESNEL_CHECK_HALF_W = 8.0


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


# --- analytic Gaussian-q oracle ---------------------------------------------------------------------------


def _focus_oracle(wl_um: float, w_mm: float, f_mm: float, z_in_mm: float = 0.0) -> tuple[float, float, float]:
    """(d, w0′, zR′) in mm: waist distance after the focusing element, focal waist radius, Rayleigh range."""
    wl_mm = wl_um * 1e-3
    q_in = complex(z_in_mm, math.pi * w_mm * w_mm / wl_mm)
    q_out = 1.0 / (1.0 / q_in - 1.0 / f_mm)
    zr = q_out.imag
    return -q_out.real, math.sqrt(wl_mm * zr / math.pi), zr


def _w_at(w0_mm: float, zr_mm: float, delta_mm: float) -> float:
    return w0_mm * math.sqrt(1.0 + (delta_mm / zr_mm) ** 2)


def _rel(measured: float, expected: float) -> float:
    return abs(measured / expected - 1.0)


# --- pipeline helpers ---------------------------------------------------------------------------------------


def _build_cache(system, source: LaserSource, surface_model: str = "ray"):
    glass = _resolve("default_glass_provider")()
    pipeline = _resolve("wave_pipeline")(system, glass, source, GridSpec(), surface_model=surface_model)
    return pipeline.build_cache(preview=False)


def _radii_mm(cache, s_mm: float) -> tuple[float, float]:
    rx, ry = _resolve("second_moment_radius")(cache.at(s_mm))
    return float(rx), float(ry)


@pytest.fixture(scope="module", params=_PARAXIAL_CASES, ids=_PARAXIAL_IDS)
def paraxial(request):
    """(f, w, oracle, cache): PARAXIAL lens at SURF 1, image plane 2f behind it, waist w at the lens (s = 0)."""
    f_mm, w_mm = request.param
    system = build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, f_mm, 2.0 * f_mm), make_surface(2)],
        wavelengths_um=(P["lambda_um"],),
    )
    source = LaserSource(P["lambda_um"], (w_mm, w_mm), 0.0, (1.0, 1.0))
    return f_mm, w_mm, _focus_oracle(P["lambda_um"], w_mm, f_mm), _build_cache(system, source)


@pytest.fixture(scope="module")
def mpd124():
    """(s_image, oracle, cache) for MPD124-M01 lit by a collimated w = 2 mm beam on the SURF 1 axis (ray model)."""
    result = _resolve("load_zmx")(_DATA / "zmx" / f"{M['part']}.zmx")
    assert result.ok, result.message
    system = result.system
    # D19: unfolded s of the image surface = Σ|DISZ| from SURF 1 = chief path to the parent focus
    s_image = sum(abs(s.thickness) for s in system.surfaces[1:-1])
    z_in = s_image - M["rfl_mm"]  # chief path from the waist (s = 0) to the mirror hit
    oracle = _focus_oracle(M["lambda_um"], M["w_in_mm"], M["rfl_mm"], z_in)
    source = LaserSource(M["lambda_um"], (M["w_in_mm"], M["w_in_mm"]), 0.0, (1.0, 1.0))
    return s_image, oracle, _build_cache(system, source, surface_model="ray")


# --- 1. PARAXIAL thin lens --------------------------------------------------------------------------------


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_paraxial_oracle_reproduces_frozen_20p14_um():
    f_mm, w_mm = _PARAXIAL_REF_CASE
    _, w0_mm, _ = _focus_oracle(P["lambda_um"], w_mm, f_mm)
    simple_mm = P["lambda_um"] * 1e-3 * f_mm / (math.pi * w_mm)  # λf/(πw)
    assert _rel(w0_mm * 1e3, P["w0_um"]) <= TOL
    assert _rel(w0_mm, simple_mm) <= TOL


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_paraxial_focal_waist_matches_gaussian_oracle(paraxial):
    f_mm, w_mm, (d_mm, w0_mm, _), cache = paraxial
    radii = _radii_mm(cache, d_mm)
    for axis, r in zip("xy", radii, strict=True):
        assert _rel(r, w0_mm) <= TOL, f"f={f_mm} w={w_mm} {axis}: ISO radius {r * 1e3:.4f} µm vs {w0_mm * 1e3:.4f} µm"


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_paraxial_converging_lens_focuses_at_plus_f(paraxial):
    """D18: exp(+i·k0·r²/2f) converges; the waist is at +f and w = √2·w0′ one Rayleigh range either side."""
    f_mm, _, (d_mm, w0_mm, zr_mm), cache = paraxial
    assert _rel(d_mm, f_mm) <= TOL  # oracle premise: zR_in ≫ f puts the waist at +f
    offsets = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * zr_mm
    radii = np.array([_radii_mm(cache, d_mm + o) for o in offsets])
    for k, axis in enumerate("xy"):
        assert int(np.argmin(radii[:, k])) == 2, f"{axis}: radius minimum not at +f: {radii[:, k]}"
        for i in (0, -1):
            expected = _w_at(w0_mm, zr_mm, offsets[i])
            assert _rel(radii[i, k], expected) <= TOL, f"{axis} at Δ={offsets[i]:+.4f} mm: {radii[i, k]} vs {expected}"


# --- 2. MPD124-M01 off-axis parabola ----------------------------------------------------------------------


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_mpd124_oracle_uses_rfl_not_parent_focal_length():
    rfl_mm = 2.0 * M["parent_focal_mm"] / (1.0 + math.cos(math.radians(45.0)))
    assert _rel(rfl_mm, M["rfl_mm"]) <= TOL
    _, w0_rfl, _ = _focus_oracle(M["lambda_um"], M["w_in_mm"], M["rfl_mm"])
    _, w0_trap, _ = _focus_oracle(M["lambda_um"], M["w_in_mm"], M["parent_focal_mm"])
    assert _rel(w0_rfl * 1e3, M["w0_um"]) <= TOL
    assert _rel(w0_trap * 1e3, M["trap_w0_um"]) <= TOL
    assert _rel(w0_trap, w0_rfl) > TOL  # the trap is outside the acceptance band


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_mpd124_criterion_with_the_field_support_is_beyond_fresnel_validity():
    # [ac08.MPD124].debye_criterion_rad, tol_rel_criterion; a = field_support_over_w · w_in_mm, z = rfl_mm
    k_per_mm = 2.0 * math.pi / (M["lambda_um"] * 1e-3)
    a_mm = M["field_support_over_w"] * M["w_in_mm"]
    criterion = k_per_mm * a_mm**4 / (8.0 * M["rfl_mm"] ** 3)  # k·a⁴/(8z³)
    assert _rel(criterion, M["debye_criterion_rad"]) <= M["tol_rel_criterion"]
    assert criterion > DEBYE_THRESHOLD_RAD
    assert criterion > FRESNEL_VALIDITY_MAX_RAD


_FRESNEL_FOCUS: dict[str, float] = {}


def _fresnel_focus_iso_radius_mm(exact_sphere: bool) -> float:
    """ISO radius at RFL of the w_in Gaussian with a converging phase, by one paraxial Fresnel transfer.

    ``exact_sphere=False``: parabolic phase (cancels the transfer's chirp exactly, the Fourier-optics focus).
    ``exact_sphere=True``: the exact sphere a ray-model mirror produces; Fresnel sees its non-parabolic part
    k·(√(r² + z²) − z − r²/2z) as spherical aberration.
    """
    key = "sphere" if exact_sphere else "parabola"
    if key not in _FRESNEL_FOCUS:
        wl_mm, z, w = M["lambda_um"] * 1e-3, M["rfl_mm"], M["w_in_mm"]
        k = 2.0 * math.pi / wl_mm
        n = FRESNEL_CHECK_N
        window = 2.0 * FRESNEL_CHECK_HALF_W * w
        c = (np.arange(n) - n // 2) * (window / n)
        r2 = c[None, :] ** 2 + c[:, None] ** 2
        residual = -k * (np.sqrt(r2 + z * z) - z) + k * r2 / (2.0 * z) if exact_sphere else 0.0
        u = np.exp(-r2 / w**2) * np.exp(1j * residual)
        focal = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u)))) ** 2
        pitch = wl_mm * z / window
        coords = (np.arange(n) - n // 2) * pitch
        radii = []
        for profile in (focal.sum(axis=0), focal.sum(axis=1)):
            p = profile / profile.sum()
            mean = np.sum(p * coords)
            radii.append(2.0 * math.sqrt(np.sum(p * (coords - mean) ** 2)))
        _FRESNEL_FOCUS[key] = float(np.mean(radii))
    return _FRESNEL_FOCUS[key]


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_fresnel_transfer_of_a_parabolic_phase_reproduces_the_rfl_waist():
    # Oracle self-check of the in-test Fresnel transfer: the parabolic focus is w0′ = λ·RFL/(πw), ac08.tol_rel
    _, w0_mm, _ = _focus_oracle(M["lambda_um"], M["w_in_mm"], M["rfl_mm"])
    assert _rel(_fresnel_focus_iso_radius_mm(exact_sphere=False), w0_mm) <= TOL


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_fresnel_transfer_of_the_mpd124_exact_sphere_misses_the_waist_tolerance():
    # Why MPD124 is not on the Fresnel side: Fresnel-propagating the exact sphere gives ≈ +9 % at RFL (> ac08.tol_rel;
    # still ≈ +3 % at its own best focus, scratch r9_mpd124.py)
    _, w0_mm, _ = _focus_oracle(M["lambda_um"], M["w_in_mm"], M["rfl_mm"])
    assert _fresnel_focus_iso_radius_mm(exact_sphere=True) / w0_mm - 1.0 > TOL


@pytest.mark.ac("AC-8")
@pytest.mark.wip
@pytest.mark.parametrize(("axis", "numerics_um"), _MPD124_AXES, ids=["x_sagittal", "y_tangential"])
def test_mpd124_focal_waist_matches_rfl_oracle(mpd124, axis, numerics_um):
    s_image, (d_mm, w0_mm, _), cache = mpd124
    s_waist = s_image - M["rfl_mm"] + d_mm
    r = _radii_mm(cache, s_waist)[_AXIS[axis]]
    assert _rel(r, w0_mm) <= TOL, f"{axis}: ISO radius {r * 1e3:.4f} µm vs oracle {w0_mm * 1e3:.4f} µm"
    assert _rel(r * 1e3, M["w0_um"]) <= TOL
    assert _rel(r * 1e3, numerics_um) <= TOL
    assert _rel(r * 1e3, M["trap_w0_um"]) > TOL, f"{axis}: waist matches the parent-focal-length trap"


@pytest.mark.ac("AC-8")
@pytest.mark.wip
def test_mpd124_converging_mirror_focuses_at_plus_rfl(mpd124):
    """D18 for the ray model: the beam narrows toward the parent focus RFL after the mirror hit, √2·w0′ one
    Rayleigh range upstream of it (the cache ends at the image surface, so only the upstream side is probed)."""
    s_image, (d_mm, w0_mm, zr_mm), cache = mpd124
    s_waist = s_image - M["rfl_mm"] + d_mm
    assert _rel(d_mm, M["rfl_mm"]) <= TOL  # oracle premise: the waist is +RFL after the mirror hit
    offsets = np.array([-1.0, -0.5, 0.0]) * zr_mm
    radii = np.array([_radii_mm(cache, s_waist + o) for o in offsets])
    for k, axis in enumerate("xy"):
        assert np.all(np.diff(radii[:, k]) < 0.0), f"{axis}: radius does not shrink toward +RFL: {radii[:, k]}"
        expected = _w_at(w0_mm, zr_mm, offsets[0])
        assert _rel(radii[0, k], expected) <= TOL, f"{axis} at Δ=−zR′: {radii[0, k]} vs {expected}"
