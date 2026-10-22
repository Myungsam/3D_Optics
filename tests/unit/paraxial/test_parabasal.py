"""paraxial/parabasal: central-difference 4×4 around the chief ray (M3b gates, plan l.488-501, D18).

Oracles: the M3a reduced 2×2 (``paraxial.reduced``) for axisymmetric lenses, the paraboloid focus of
MPD124-M01 (RFL = 2·f_p/(1 + cos 45°) = 50.8 mm, both Coddington foci), the analytic 4×4 of a
cylinder rotated 45° (cyl45.zmx), Snell's tilted-plane obliquity factors cos θ′/cos θ, and the
thin-lens Gaussian waist distance f/(1 + (f/zR)²).
"""

from __future__ import annotations

import importlib
import math
import tomllib
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, PARABASAL_EPS, RayBundle
from optray.contracts.wave_types import PilotState, pilot_from_waist
from optray.geometry.frames import surface_frames
from optray.glass.catalog import default_glass_provider
from optray.paraxial.parabasal import parabasal_matrices, propagate_Q, tangent_bases
from optray.paraxial.reduced import element_matrices
from optray.trace.aiming import aim_chief_ray
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx

_DATA = Path(__file__).parents[2] / "data"
_CONSTANTS = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))
PB = _CONSTANTS["decisions"]["parabasal"]
AC06 = _CONSTANTS["ac06"]
AC08_MPD = _CONSTANTS["ac08"]["MPD124"]
ANALYTIC_TOL = PB["tol_cyl45_vs_analytic"]
"""Analytic 4×4 oracles (cyl45, tilted plate, thin lens): central differences are exact to ~1e-10 there."""
SEED_TOL = 1e-12
"""Same chief, different trace start: identical rays up to round-off."""
BASIS_TOL = 1e-12
"""Orthonormality / right-handedness / mirror rule of the transported bases: double-precision round-off."""
START_BASIS_TOL = 1e-15
"""An on-axis chief returns the global axes exactly."""
FOCUS_POSITION_TOL_MM = 1e-6
"""Traced reflected-chief focus vs the parent focus: the aperture-centre chief is aimed to 1e-9 mm."""
WAIST_REL_TOL = 1e-9
"""Analytic Gaussian waist behind a thin lens: Q propagation is exact up to round-off."""
BFL_REL_TOL = 1e-3
"""LA1131 pilot waist vs the vertex back distance built from the spec (BFL is quoted to 0.1 mm of 46.3)."""
GAP_ATOL = 1e-14
Q_ABCD_ATOL = 1e-12
Q_SYMMETRY_ATOL = 1e-8
"""propagate_Q keeps Q symmetric only to the 1e-8 symplectic gate of the matrix it is given."""

J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
_X, _Y = [0, 2], [1, 3]  # reduced (position, n·u) indices of each axis
_CROSS = np.array([[(r % 2) != (c % 2) for c in range(4)] for r in range(4)])


@cache
def _glass():
    return default_glass_provider()


@cache
def _system(part: str) -> zt.LensSystem:
    result = load_zmx(_DATA / "zmx" / f"{part}.zmx")
    assert result.ok, f"{part}: {result.message}"
    return result.system


def _wl(part: str) -> float:
    if part in AC06:
        return AC06[part]["ref_wl_um"]
    system = _system(part)
    return system.wavelengths_um[system.primary_wl_index]


def _aimed(part: str, field_deg: tuple[float, float] = (0.0, 0.0)):
    system = _system(part)
    chief = aim_chief_ray(system, (*field_deg, 0.0), _wl(part), _glass())
    return trace(system, chief, _glass())


def _axial(part: str, start=(0.0, 0.0, -1.0)):
    """Ray along global +z from ``start`` (MPD124: the OAP's mechanical axis, the aperture centre)."""
    bundle = RayBundle(np.array([start]), np.array([[0.0, 0.0, 1.0]]), _wl(part))
    return trace(_system(part), bundle, _glass())


def _mats(part: str, chief) -> list[np.ndarray]:
    return parabasal_matrices(_system(part), chief, _wl(part), _glass())


def _symplectic_error(m: np.ndarray) -> float:
    return float(np.linalg.norm(m.T @ J @ m - J))


def _with_gaps(chief, mats, media) -> np.ndarray:
    """System 4×4 from the surface entries and the chief-ray gaps ``[[I, (L/n)·I], [0, I]]``."""
    pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
    total = np.eye(4)
    for j, m in enumerate(mats):
        k = chief.start_surface + j
        total = m @ total
        if j + 1 < len(mats):
            gap = np.eye(4)
            gap[:2, 2:] = float((pos[j + 2] - pos[j + 1]) @ dirs[j + 1]) / media[k] * np.eye(2)
            total = gap @ total
    return total


def _reduced_system(system, wl_um, axis) -> np.ndarray:
    total = np.eye(2)
    for _label, m, _s in element_matrices(system, wl_um, _glass(), axis):
        total = m @ total
    return total


def _focus(block: np.ndarray, n_out: float) -> float:
    """Distance along the outgoing chief ray to the focus of a collimated input: ``−n′·A/C``."""
    return -n_out * block[0, 0] / block[1, 0]


# --- contract -------------------------------------------------------------------------------------


def test_entrypoints_resolve():
    for key, fn in (("parabasal_matrices", parabasal_matrices), ("propagate_Q", propagate_Q)):
        module, attr = ENTRYPOINTS[key].split(":")
        assert getattr(importlib.import_module(module), attr) is fn


def test_default_eps_is_the_decided_perturbation():
    assert PARABASAL_EPS == (PB["eps_position_mm"], PB["eps_direction_rad"])


def test_one_4x4_per_traced_surface():
    chief = _aimed("LA1131")
    mats = _mats("LA1131", chief)
    assert len(mats) == chief.pos.shape[0] - 1 == len(_system("LA1131").surfaces) - 1
    assert all(m.shape == (4, 4) and m.dtype == np.float64 for m in mats)


# --- gate: axisymmetric lenses equal M3a ------------------------------------------------------------


@pytest.mark.parametrize("part", PB["axisymmetric_parts"])
def test_axisymmetric_surfaces_match_reduced_2x2(part):
    system, wl = _system(part), _wl(part)
    chief = _aimed(part)
    mats = _mats(part, chief)
    for axis, idx in (("x", _X), ("y", _Y)):
        reduced = {label: m for label, m, _s in element_matrices(system, wl, _glass(), axis)}
        for j, m in enumerate(mats):
            expected = reduced[f"S{chief.start_surface + j}"]
            block = m[np.ix_(idx, idx)]
            tol = PB["tol_rel_vs_2x2"]
            np.testing.assert_allclose(block, expected, rtol=tol, atol=tol * np.abs(expected).max())
    for m in mats:
        assert np.abs(m[_CROSS]).max() <= PB["max_offdiag"]


@pytest.mark.parametrize("part", PB["axisymmetric_parts"])
def test_axisymmetric_system_with_chief_gaps_matches_reduced(part):
    system, wl = _system(part), _wl(part)
    chief = _aimed(part)
    total = _with_gaps(chief, _mats(part, chief), _glass().indices(system, wl))
    tol = PB["tol_rel_vs_2x2"]
    for axis, idx in (("x", _X), ("y", _Y)):
        expected = _reduced_system(system, wl, axis)
        np.testing.assert_allclose(total[np.ix_(idx, idx)], expected, rtol=tol, atol=tol * np.abs(expected).max())
    assert np.abs(total[_CROSS]).max() <= PB["max_offdiag"]


# --- gate: symplectic ---------------------------------------------------------------------------------


_SYMPLECTIC_CASES = [
    ("LA1131", "aimed", (0.0, 0.0)),
    ("LA1131", "aimed", (3.0, 4.0)),  # skew chief: rotated start basis, refraction off the meridian
    ("45-089", "aimed", (0.0, 0.0)),  # S1 R = 4.1 mm: needs the Richardson step (2.4e-8 without)
    ("45-089", "aimed", (0.0, 5.0)),
    ("AL100200G", "aimed", (0.0, 0.0)),
    ("AL100200G", "aimed", (2.0, 0.0)),
    ("MPD124-M01", "axial", None),
    ("cyl45", "aimed", (1.0, 2.0)),
    ("plate_coordbrk20", "aimed", (0.0, 0.0)),
    ("mirror_fold", "aimed", (2.0, -3.0)),
]


@pytest.mark.parametrize(("part", "how", "field"), _SYMPLECTIC_CASES)
def test_every_surface_is_symplectic(part, how, field):
    chief = _aimed(part, field) if how == "aimed" else _axial(part)
    for j, m in enumerate(_mats(part, chief)):
        assert _symplectic_error(m) <= PB["max_symplectic_norm"], f"{part} entry {j}"


# --- gate: MPD124 Coddington foci ---------------------------------------------------------------------


def test_mpd124_coddington_foci_equal_the_reflected_focal_length():
    """Collimated along the mechanical axis (the aperture centre, global y = 0): a paraboloid is
    stigmatic, so the tangential (y, fold plane) and sagittal (x) foci both lie at RFL."""
    part = PB["coddington_part"]
    chief = _axial(part)
    mirror = next(s.index for s in _system(part).surfaces if s.is_mirror)
    m = _mats(part, chief)[mirror - chief.start_surface]
    n_out = _glass().indices(_system(part), _wl(part))[mirror]
    f_s, f_t = _focus(m[np.ix_(_X, _X)], n_out), _focus(m[np.ix_(_Y, _Y)], n_out)
    rfl, tol = PB["coddington_rfl_mm"], PB["tol_coddington"]
    assert f_t == pytest.approx(rfl, abs=tol)
    assert f_s == pytest.approx(rfl, abs=tol)
    assert abs(f_t - f_s) <= tol
    assert rfl == AC08_MPD["rfl_mm"]
    assert np.abs(m[_CROSS]).max() <= PB["max_offdiag"]
    # the traced focus agrees: the reflected chief ray reaches the parent focus after RFL
    hit, d = chief.pos[mirror, 0], chief.dir[mirror, 0]
    vertex = np.array(surface_frames(_system(part))[mirror].matrix)[:3, 3]
    focus = vertex + np.array([0.0, 0.0, 1.0 / (2.0 * _system(part).surfaces[mirror].curv)])
    np.testing.assert_allclose(hit + f_t * d, focus, atol=FOCUS_POSITION_TOL_MM)


def test_mpd124_coddington_foci_through_the_aimed_chief_on_the_aperture_centre():
    """The GUI path: ``aim_chief_ray(target_local=(ap.dx, ap.dy))`` on the stop's clear-aperture centre."""
    part = PB["coddington_part"]
    system = _system(part)
    ap = system.surfaces[system.stop_index].apertures[0]
    chief = trace(
        system, aim_chief_ray(system, (0.0, 0.0, 0.0), _wl(part), _glass(), target_local=(ap.dx, ap.dy)), _glass()
    )
    assert chief.valid[0]
    mirror = next(s.index for s in system.surfaces if s.is_mirror)
    m = _mats(part, chief)[mirror - chief.start_surface]
    n_out = _glass().indices(system, _wl(part))[mirror]
    tol = PB["tol_coddington"]
    assert _focus(m[np.ix_(_X, _X)], n_out) == pytest.approx(PB["coddington_rfl_mm"], abs=tol)
    assert _focus(m[np.ix_(_Y, _Y)], n_out) == pytest.approx(PB["coddington_rfl_mm"], abs=tol)


# --- gate: cyl45 against the analytic 4×4 --------------------------------------------------------------


def test_cyl45_has_cross_terms_matching_the_analytic_4x4():
    """TOROIDAL y-curvature c (x flat) rotated +45° about z: local y = (−sin 45°, cos 45°) in global
    x, y, so the reduced power is ``(n − 1)·c·ŷŷᵀ`` and every other surface is the identity."""
    part = PB["cyl45_file"].removesuffix(".zmx")
    system = _system(part)
    chief = _aimed(part)
    media = _glass().indices(system, _wl(part))
    toroidal = next(s for s in system.surfaces if s.kind == "TOROIDAL")
    power = (media[toroidal.index] - media[toroidal.index - 1]) * toroidal.curv
    y_local = np.array([-math.sin(math.pi / 4), math.cos(math.pi / 4)])
    for j, m in enumerate(_mats(part, chief)):
        k = chief.start_surface + j
        expected = np.eye(4)
        if k == toroidal.index:
            expected[2:, :2] = -power * np.outer(y_local, y_local)
            assert abs(m[2, 1]) > 1e3 * ANALYTIC_TOL  # x/y coupling is present
        np.testing.assert_allclose(m, expected, rtol=0, atol=ANALYTIC_TOL, err_msg=f"surface {k}")


# --- Rodrigues and mirror transport ------------------------------------------------------------------


def test_tilted_plate_refraction_gives_the_obliquity_factors():
    """plate_coordbrk20: on-axis chief at θ = 20° to the plate normal (tilt about x, so y is
    tangential). Entry: tangential ``diag(cos θ′/cos θ, cos θ/cos θ′)``; exit: its inverse."""
    part = "plate_coordbrk20"
    system = _system(part)
    chief = _aimed(part)
    media = _glass().indices(system, _wl(part))
    glass_surface = next(i for i, n in enumerate(media) if n > 1.0)
    theta = math.radians(20.0)
    theta_g = math.asin(math.sin(theta) / media[glass_surface])
    ratio = math.cos(theta_g) / math.cos(theta)
    mats = _mats(part, chief)
    for k, r in ((glass_surface, ratio), (glass_surface + 1, 1.0 / ratio)):
        expected = np.diag([1.0, r, 1.0, 1.0 / r])
        np.testing.assert_allclose(mats[k - chief.start_surface], expected, rtol=0, atol=ANALYTIC_TOL)


def test_flat_fold_mirror_keeps_x_and_negates_y():
    """Right-handed transport through a reflection (module docstring): x → x, y → −y."""
    part = "mirror_fold"
    system = _system(part)
    chief = _aimed(part)
    mirror = next(s.index for s in system.surfaces if s.is_mirror)
    m = _mats(part, chief)[mirror - chief.start_surface]
    np.testing.assert_allclose(m, np.diag([1.0, -1.0, 1.0, -1.0]), rtol=0, atol=ANALYTIC_TOL)


@pytest.mark.parametrize(
    ("part", "how", "field"), [("MPD124-M01", "axial", None), ("mirror_fold", "aimed", (2.0, -3.0))]
)
def test_mirror_basis_follows_the_lead_rule(part, how, field):
    """Lead decision (shared with surface_op a1/a2): x′ = x − 2(x·N)N, z′ = outgoing chief direction,
    y′ = z′ × x′ (= −reflect(y)); N is the surface normal at the chief hit (from the sag gradient)."""
    system = _system(part)
    chief = _aimed(part, field) if how == "aimed" else _axial(part)
    mirror = next(s for s in system.surfaces if s.is_mirror)
    b_in, b_out = tangent_bases(system, chief)[mirror.index - chief.start_surface]
    frame = np.array(surface_frames(system)[mirror.index].matrix)
    rot, origin = frame[:3, :3], frame[:3, 3]
    local = (chief.pos[mirror.index - chief.start_surface + 1, 0] - origin) @ rot
    sag = ENTRYPOINTS[f"sag.{mirror.kind}"].split(":")
    _, gx, gy = getattr(importlib.import_module(sag[0]), sag[1])(mirror, local[:1], local[1:2])
    normal = rot @ np.array([-gx[0], -gy[0], 1.0])
    normal /= np.linalg.norm(normal)
    x_new = b_in[0] - 2.0 * (b_in[0] @ normal) * normal
    z_new = chief.dir[mirror.index - chief.start_surface + 1, 0]
    np.testing.assert_allclose(b_out[0], x_new, atol=BASIS_TOL)
    np.testing.assert_allclose(b_out[1], np.cross(z_new, x_new), atol=BASIS_TOL)
    y_reflected = b_in[1] - 2.0 * (b_in[1] @ normal) * normal
    np.testing.assert_allclose(b_out[1], -y_reflected, atol=BASIS_TOL)


def test_each_surface_traces_the_decided_ray_count(monkeypatch):
    """[decisions.parabasal].n_rays: Richardson at eps and eps/2, one trace call per surface."""
    from optray.paraxial import parabasal

    counts = []

    def counting_trace(system, rays, glass, *, start_surface=1):
        counts.append(rays.pos.shape[0])
        return trace(system, rays, glass, start_surface=start_surface)

    monkeypatch.setattr(parabasal, "trace", counting_trace)
    chief = _aimed("LA1131")
    mats = _mats("LA1131", chief)
    assert counts == [PB["n_rays"]] * len(mats)


@pytest.mark.parametrize(("part", "how", "field"), _SYMPLECTIC_CASES)
def test_tangent_bases_are_right_handed_and_continuous(part, how, field):
    chief = _aimed(part, field) if how == "aimed" else _axial(part)
    dirs = chief.dir[:, 0]
    bases = tangent_bases(_system(part), chief)
    assert len(bases) == dirs.shape[0] - 1
    for j, (b_in, b_out) in enumerate(bases):
        for b, d in ((b_in, dirs[j]), (b_out, dirs[j + 1])):
            np.testing.assert_allclose(b @ b.T, np.eye(2), atol=BASIS_TOL)
            np.testing.assert_allclose(b @ d, 0.0, atol=BASIS_TOL)
            np.testing.assert_allclose(np.cross(b[0], b[1]), d, atol=BASIS_TOL)
        if j + 1 < len(bases):
            assert np.array_equal(b_out, bases[j + 1][0])


def test_on_axis_chief_keeps_the_global_axes():
    b_in, _ = tangent_bases(_system("LA1131"), _aimed("LA1131"))[0]
    np.testing.assert_allclose(b_in, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=START_BASIS_TOL)


@pytest.mark.parametrize("tilt_rad", [1e-3, 1e-5, 1e-7])
def test_start_basis_stays_orthonormal_for_a_chief_close_to_minus_z(tilt_rad):
    from optray.paraxial.parabasal import _initial_basis

    d = np.array([math.sin(tilt_rad), 0.0, -math.cos(tilt_rad)])
    b = _initial_basis(d)
    np.testing.assert_allclose(b @ b.T, np.eye(2), atol=BASIS_TOL)
    np.testing.assert_allclose(b @ d, 0.0, atol=BASIS_TOL)
    np.testing.assert_allclose(np.cross(b[0], b[1]), d, atol=BASIS_TOL)


# --- jacobian_seed indexing --------------------------------------------------------------------------


def test_entries_follow_the_chief_start_surface():
    """``JacobianSeed(i)`` is entry ``i − chief.start_surface``: a chief started inside the first
    glass of 45-089 gives the full-trace entries from surface 2 on."""
    part = "45-089"
    full = _mats(part, _aimed(part))
    bundle = RayBundle(np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, 1.0]]), _wl(part), surface_index=2)
    late = trace(_system(part), bundle, _glass(), start_surface=2)
    mats = _mats(part, late)
    assert len(mats) == len(full) - 1
    for i in range(2, len(_system(part).surfaces)):
        np.testing.assert_allclose(mats[i - late.start_surface], full[i - 1], rtol=0, atol=SEED_TOL)


# --- D18 sign: converging lenses put the pilot waist downstream -----------------------------------


def _thin_lens(f_mm: float):
    system = zt.build_system(
        [
            zt.make_surface(0, thickness=math.inf),
            zt.paraxial_surface(1, f_mm, 2.0 * f_mm, is_stop=True),
            zt.make_surface(2),
        ]
    )

    class Air:
        def indices(self, system, wl_um):
            return (1.0,) * len(system.surfaces)

    bundle = RayBundle(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 1.0]]), 0.6328)
    return system, Air(), trace(system, bundle, Air())


def test_d18_converging_f100_lens_focuses_at_plus_100():
    f, w0, wl = 100.0, 1.0, 0.6328
    system, air, chief = _thin_lens(f)
    m = parabasal_matrices(system, chief, wl, air)[0]
    expected = np.eye(4)
    expected[2:, :2] = -np.eye(2) / f
    np.testing.assert_allclose(m, expected, rtol=0, atol=ANALYTIC_TOL)
    pilot = pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, 1.0, wl, IDENTITY_FRAME)
    out = PilotState(propagate_Q(pilot.Q, m), 0.0, 1.0, wl, IDENTITY_FRAME)
    z_r = math.pi * w0 * w0 / (wl * 1e-3)
    for s_waist in out.s_waist_mm:
        assert s_waist == pytest.approx(f / (1.0 + (f / z_r) ** 2), rel=WAIST_REL_TOL)
        assert s_waist > 0.0
    assert np.all(np.diag(np.linalg.inv(out.Q).real) < 0.0)  # n/R < 0: converging (D18)


def test_d18_la1131_pilot_waist_downstream_matches_the_reduced_chain():
    part, w0 = "LA1131", 1.0
    system, wl = _system(part), _wl(part)
    chief = _aimed(part)
    media = _glass().indices(system, wl)
    total = _with_gaps(chief, _mats(part, chief), media)
    q_in = pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, 1.0, wl, IDENTITY_FRAME).Q
    s_last = float(chief.pos[-1, 0, 2])
    out = PilotState(propagate_Q(q_in, total), s_last, media[-1], wl, IDENTITY_FRAME)
    m2 = _reduced_system(system, wl, "y")
    q_ref = complex((m2[0, 0] * q_in[0, 0] + m2[0, 1]) / (m2[1, 0] * q_in[0, 0] + m2[1, 1]))
    bfl_vertex = sum(abs(s.thickness) for s in system.surfaces[1:-2]) + AC06[part]["expected_bfl_mm"]
    for s_waist in out.s_waist_mm:
        assert s_waist == pytest.approx(s_last - q_ref.real, rel=PB["tol_rel_vs_2x2"])
        assert s_waist > float(chief.pos[1, 0, 2])  # downstream of the lens
        assert s_waist == pytest.approx(bfl_vertex, rel=BFL_REL_TOL)


# --- propagate_Q --------------------------------------------------------------------------------------


def test_propagate_q_free_space_adds_d_over_n():
    q = np.array([[2.0 + 3.0j, 0.5], [0.5, -1.0 + 4.0j]])
    gap = np.eye(4)
    gap[:2, 2:] = 7.0 / 1.5 * np.eye(2)
    np.testing.assert_allclose(propagate_Q(q, gap), q + 7.0 / 1.5 * np.eye(2), atol=GAP_ATOL)


def test_propagate_q_general_matrix_matches_the_abcd_law_and_stays_symmetric():
    chief = _aimed("cyl45", (1.0, 2.0))
    m = _mats("cyl45", chief)[1]
    q = np.array([[10.0 + 50.0j, 1.0 + 2.0j], [1.0 + 2.0j, -4.0 + 30.0j]])
    a, b, c, d = m[:2, :2], m[:2, 2:], m[2:, :2], m[2:, 2:]
    out = propagate_Q(q, m)
    np.testing.assert_allclose(out @ (c @ q + d), a @ q + b, atol=Q_ABCD_ATOL)
    np.testing.assert_allclose(out, out.T, atol=Q_SYMMETRY_ATOL)
    assert out.dtype == np.complex128


def test_propagate_q_rejects_bad_shapes():
    with pytest.raises(ValueError, match="shape|must be"):
        propagate_Q(np.eye(3, dtype=complex), np.eye(4))
    with pytest.raises(ValueError, match="must be"):
        propagate_Q(np.eye(2, dtype=complex), np.eye(2))


# --- errors -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [(0.0, 1e-5), (1e-3, -1e-5), (math.nan, 1e-5), (1e-3, math.inf)])
def test_bad_eps_raises(eps):
    with pytest.raises(ValueError, match="eps"):
        parabasal_matrices(_system("LA1131"), _aimed("LA1131"), _wl("LA1131"), _glass(), eps)


def test_failed_chief_raises_with_the_reason():
    """MPD124 aimed through the stop centre hits the parent vertex, outside the OAP aperture."""
    chief = _aimed("MPD124-M01")
    assert not chief.valid[0]
    with pytest.raises(ValueError, match="VIGNETTED"):
        _mats("MPD124-M01", chief)


def test_multi_ray_chief_raises():
    bundle = RayBundle(np.array([[0.0, 0.0, -1.0], [0.1, 0.0, -1.0]]), np.tile([0.0, 0.0, 1.0], (2, 1)), 0.5876)
    chief = trace(_system("LA1131"), bundle, _glass())
    with pytest.raises(ValueError, match="exactly one ray"):
        _mats("LA1131", chief)


def test_truncated_sub_systems_keep_the_lens_system_stop_invariant(monkeypatch):
    """LA1131 with its stop moved to surface 3: the k = 1 and k = 2 sub-systems end before it, so they have
    no ``is_stop`` surface and (LensSystem invariant) ``stop_index`` = 1, not the clamped last surface."""
    from dataclasses import replace

    from optray.paraxial import parabasal

    base = _system("LA1131")
    surfaces = tuple(replace(s, is_stop=s.index == 3) for s in base.surfaces)
    system = replace(base, surfaces=surfaces, stop_index=3)
    seen = []

    def recording_trace(system, rays, glass, *, start_surface=1):
        stops = [s.index for s in system.surfaces if s.is_stop]
        seen.append((len(system.surfaces), system.stop_index, stops[0] if stops else 1))
        return trace(system, rays, glass, start_surface=start_surface)

    monkeypatch.setattr(parabasal, "trace", recording_trace)
    bundle = RayBundle(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 1.0]]), _wl("LA1131"))
    chief = trace(system, bundle, _glass())
    parabasal_matrices(system, chief, _wl("LA1131"), _glass())
    assert {n for n, _, _ in seen} == {2, 3, 4}
    assert all(stop == expected for _, stop, expected in seen), seen
