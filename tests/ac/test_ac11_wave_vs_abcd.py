"""AC-11: surface-by-surface wave section vs the ideal ABCD/Gaussian-q section (plan l.797).

Setup ([ac11]): LA1131 at lambda = 0.6328 um, collimated laser w = 1 mm with its waist at the SURF 1 vertex
(s = 0, D19; with z_R = pi w^2 / lambda ~ 5 m the waist position does not matter). Planes (unfolded chief-ray s):

- ``inside_lens``  s = 2.67 mm, mid glass (plan R2: the plane meets the front sphere at r = 11.42 mm >> w)
- ``after_exit``   s = 10 mm (behind the plano exit face at s = 5.34)
- ``BFL-zR``, ``BFL``, ``BFL+zR``: around the paraxial back focus s_F = s_V2 + BFL; z_R is the image-side
  Rayleigh range of the ideal beam
- ``2*EFL``        s = 2 EFL

The ZMX image surface of LA1131 sits at s = 49.545 mm, before the paraxial focus (s_F = 51.807 mm at 0.6328 um),
and ``s_range`` ends at the last surface, so the test moves the image surface to ``_IMAGE_S_FACTOR`` x 2 EFL.

Checks, for surface_model in [ac11].surface_models ("hybrid", "ray") and for the 1 deg COORDBRK-tilted variant:

1. ISO 11146 x/y radius of the wave section (``FieldCache.at``) vs the independent in-test q trace, +-tol_rel.
2. Radius of the ideal section (``FieldCache.ideal_at``, same grid) vs the same oracle, +-tol_rel.
3. Wave vs ideal radius on the same grid, +-tol_rel (the AC wording).
4. Session level: ``SectionResult.radius_wave_mm`` vs ``radius_ideal_mm`` (and the oracle).
5. GUI (W6): the section view shows the wave/ideal pair at the cursor s and redraws both when s moves.

Independent oracle: the prescription is read from the fixture text (not the loader), n(lambda) from an in-test
Sellmeier evaluation of the N-BK7 record in ``tests/data/glass_fixture.json``. The beam is traced as a complex q along
the chief ray, with the Coddington tilted-interface rules (P = (n' cos t' - n cos t) / R):
tangential ``n' cos^2 t' / q' = n cos^2 t / q - P``, sagittal ``n' / q' = n / q - P``, free space ``q' = q + L``;
``w = sqrt(-lambda0 / (pi n Im(1/q)))`` (Siegman, D18). On axis (t = 0) this is the plain ABCD q law. In the tilted
variant the beam axis is global z through the SURF 1 vertex, so the incidence angle at the sphere vertex is the
tilt; the plano exit face sees the refracted angle.

Source axis assumption: the contract places the source on the unfolded s axis with s = 0 at the SURF 1 vertex
(``LaserSource.waist_s_mm``, D19) but does not say which direction that axis has when SURF 1 itself is a COORDBRK.
The test assumes the source keeps the global z axis (it lies upstream of the break, so the break tilts the lens,
not the beam); a contract note is requested in ``ccr/fix-ac-numerics.md``.

The field frame's x/y orientation is not fixed by the contract, so the tilted variant compares the sorted
(min, max) radii with the sorted (sagittal, tangential) oracle. At 1 deg the tangential radius at BFL+-zR moves by
~1.9 %, just under the 2 % budget, so a pipeline that ignored the tilt would still pass that comparison. A separate
test therefore requires the measured astigmatic split (principal axes of the intensity second moments, so the frame
orientation does not matter) to be at least [ac11].min_tilt_split_fraction of the oracle split at BFL+-zR.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import LensSystem, build_system, make_surface

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    _ALL = tomllib.load(_fh)
C = _ALL["ac11"]
_TOL = C["tol_rel"]  # ac11.tol_rel
# ac11.tol_rel_wave_focus_pm_zR: user decision (I4) for the WAVE radius at BFL±zR only; LA1131's real spherical
# aberration at w = 1 mm moves the wave focus 22 µm toward the lens (−2.1 % / +2.3 % vs the q oracle there).
_TOL_WAVE_FOCUS_PM_ZR = C["tol_rel_wave_focus_pm_zR"]
_FOCUS_PM_ZR_PLANES = ("BFL-zR", "BFL+zR")


def _tol_wave(plane: str) -> float:
    """Tolerance of a wave-radius comparison at ``plane`` (ideal-vs-oracle comparisons keep ``_TOL``)."""
    return _TOL_WAVE_FOCUS_PM_ZR if plane in _FOCUS_PM_ZR_PLANES else _TOL


_TOL_S = _ALL["ac23"]["tol_abs_s_mm"]  # ac23.tol_abs_s_mm: cursor s equality
_TOL_N = _ALL["ac04"]["tol_abs_index"]  # ac04.tol_abs_index: medium index of the glass plane
_REF_EFL = _ALL["ac06"]["LA1131"]  # oracle sanity check against the AC-6 expected cardinal values
_TOL_REF = _ALL["ac06"]["tol_rel_self_consistency"]  # ac06.tol_rel_self_consistency

_LAMBDA_UM = C["lambda_um"]
_W_MM = C["w_mm"]
_MODELS = C["surface_models"]
_TILT_DEG = C["tilt_variant_deg"]
_PLANES = ["inside_lens", "after_exit", *C["s_relative_planes"]]
_VARIANTS = {"on_axis": 0.0, "tilt": _TILT_DEG}
_MIN_SPLIT_FRACTION = C["min_tilt_split_fraction"]  # ac11.min_tilt_split_fraction
_SPLIT_PLANES = ["BFL-zR", "BFL+zR"]  # where the 1 deg tilt moves the tangential radius most
# Self-check of _principal_radii (design inputs): N samples over +-_CHECK_HALF_W radii, axes rotated off the grid.
# A Gaussian sampled at >= 25 px per radius over +-5 w has second moments exact to ~1e-12, so _CHECK_RTOL only
# has to resolve a split far below the ~1.9 % tested; it is not an AC tolerance.
_CHECK_N = 256
_CHECK_HALF_W = 5.0
_CHECK_ROTATION_DEG = 30.0
_CHECK_RTOL = 1e-6

_IMAGE_S_FACTOR = 1.25  # image surface moved to 1.25 x (2 EFL) so every plane is inside s_range (not a tolerance)
_CACHE_TIMEOUT_S = 300.0  # hang guard for the session cache build; latency is AC-18's job (not a tolerance)
_GUI_TIMEOUT_MS = 5000  # hang guard for GUI repaint; latency is AC-23's job (not a tolerance)

_MEMO: dict[tuple, object] = {}


def _resolve(key: str):
    import importlib

    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


# --- independent oracle -----------------------------------------------------------


def _n_glass(name: str, wl_um: float) -> float:
    """Sellmeier (formula 2: n^2 = 1 + c0 + sum B_i l^2 / (l^2 - C_i)) of the fixture record [c0, B1, C1, B2, C2, B3, C3]."""
    import json

    records = json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
    rec = next(r["record"] for r in records if r["record"]["name"] == name)
    assert rec["formula"] == "formula 2", rec["formula"]
    c = rec["coefficients"]
    l2 = wl_um * wl_um
    return float(np.sqrt(1.0 + c[0] + sum(c[i] * l2 / (l2 - c[i + 1]) for i in (1, 3, 5))))


def _fixture_prescription() -> dict[int, dict[str, object]]:
    """{surf: {curv, disz, glas}} straight from the ZMX text (ASCII, CRLF)."""
    text = (_DATA / "zmx" / f"{C['part']}.zmx").read_text(encoding="ascii")
    surfs: dict[int, dict[str, object]] = {}
    cur: dict[str, object] | None = None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "SURF":
            cur = surfs.setdefault(int(f[1]), {"curv": 0.0, "disz": 0.0, "glas": None})
        elif cur is not None and f[0] == "CURV":
            cur["curv"] = float(f[1])
        elif cur is not None and f[0] == "DISZ":
            cur["disz"] = np.inf if f[1].upper().startswith("INF") else float(f[1])
        elif cur is not None and f[0] == "GLAS":
            cur["glas"] = f[1]
    return surfs


def _lens(wl_um: float) -> tuple[float, float, float]:
    """(R1, center thickness, n_glass) of the plano-convex singlet: SURF 1 sphere, glass, SURF 2 plane."""
    p = _fixture_prescription()
    assert p[1]["curv"] != 0.0 and p[2]["curv"] == 0.0 and p[2]["glas"] is None, p
    return 1.0 / float(p[1]["curv"]), float(p[1]["disz"]), _n_glass(str(p[1]["glas"]), wl_um)


def _cardinal(wl_um: float) -> tuple[float, float]:
    """(EFL, BFL from the exit vertex) of the singlet in reduced ABCD form."""
    r1, t, n = _lens(wl_um)
    power = (n - 1.0) / r1
    efl = 1.0 / power
    return efl, efl - t / n


def _refract(q: complex, n1: float, n2: float, a1: float, a2: float, curv: float, tangential: bool) -> complex:
    p = (n2 * np.cos(a2) - n1 * np.cos(a1)) * curv
    if tangential:
        return (n2 * np.cos(a2) ** 2) / (n1 * np.cos(a1) ** 2 / q - p)
    return n2 / (n1 / q - p)


def _oracle_q(tilt_deg: float, s_mm: float, tangential: bool) -> tuple[complex, float]:
    """Physical q and medium index at unfolded chief-ray s (s >= 0)."""
    r1, t, n = _lens(_LAMBDA_UM)
    a1 = float(np.radians(tilt_deg))
    a1p = float(np.arcsin(np.sin(a1) / n))
    glass_path = t / np.cos(a1p)  # chief-ray path from the sphere vertex to the plano face
    q = complex(0.0, np.pi * _W_MM**2 / (_LAMBDA_UM * 1e-3))  # waist at s = 0, in air
    q = _refract(q, 1.0, n, a1, a1p, 1.0 / r1, tangential)
    if s_mm <= glass_path:
        return q + s_mm, n
    q = _refract(q + glass_path, n, 1.0, a1p, a1, 0.0, tangential)
    return q + (s_mm - glass_path), 1.0


def _w_from_q(q: complex, n: float) -> float:
    return float(np.sqrt(-_LAMBDA_UM * 1e-3 / (np.pi * n * (1.0 / q).imag)))


def _oracle_radii(tilt_deg: float, s_mm: float) -> tuple[float, float]:
    """(w_sagittal, w_tangential) in mm."""
    return tuple(_w_from_q(*_oracle_q(tilt_deg, s_mm, tan)) for tan in (False, True))  # type: ignore[return-value]


def _plane_s(name: str) -> float:
    efl, bfl = _cardinal(_LAMBDA_UM)
    _r1, t, _n = _lens(_LAMBDA_UM)
    s_focus = t + bfl
    z_r = _oracle_q(0.0, s_focus, tangential=True)[0].imag  # image-side Rayleigh range (Im q is constant in air)
    table = {
        "inside_lens": C["s_inside_lens_mm"],
        "after_exit": C["s_after_exit_mm"],
        "BFL-zR": s_focus - z_r,
        "BFL": s_focus,
        "BFL+zR": s_focus + z_r,
        "2*EFL": 2.0 * efl,
    }
    return float(table[name])


def _expected(variant: str, s_mm: float) -> np.ndarray:
    w_sag, w_tan = _oracle_radii(_VARIANTS[variant], s_mm)
    if variant == "on_axis":
        return np.array([w_sag, w_tan])  # rotationally symmetric: x and y each
    return np.sort([w_sag, w_tan])


def _measured(variant: str, radii) -> np.ndarray:
    r = np.asarray(radii, dtype=float)
    return r if variant == "on_axis" else np.sort(r)


def _iso_radius_intensity(intensity: np.ndarray, dx: float, dy: float) -> tuple[float, float]:
    """Plain second-moment 1/e^2 radius 2*sigma of a clean (noise-free) intensity."""
    i = np.asarray(intensity, dtype=float)
    ny, nx = i.shape
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    total = i.sum()
    px, py = i.sum(axis=0) / total, i.sum(axis=1) / total
    cx, cy = (px * x).sum(), (py * y).sum()
    return 2.0 * float(np.sqrt((px * (x - cx) ** 2).sum())), 2.0 * float(np.sqrt((py * (y - cy) ** 2).sum()))


def _principal_radii(intensity: np.ndarray, dx: float, dy: float) -> tuple[float, float]:
    """(min, max) 2*sigma radii along the principal axes of the intensity second-moment matrix (any frame rotation)."""
    i = np.asarray(intensity, dtype=float)
    ny, nx = i.shape
    x = ((np.arange(nx) - nx // 2) * dx)[None, :]
    y = ((np.arange(ny) - ny // 2) * dy)[:, None]
    p = i / i.sum()
    cx, cy = (p * x).sum(), (p * y).sum()
    sxx = (p * (x - cx) ** 2).sum()
    syy = (p * (y - cy) ** 2).sum()
    sxy = (p * (x - cx) * (y - cy)).sum()
    lo, hi = np.linalg.eigvalsh(np.array([[sxx, sxy], [sxy, syy]]))
    return 2.0 * float(np.sqrt(lo)), 2.0 * float(np.sqrt(hi))


def _split(radii) -> float:
    """Astigmatic split max/min - 1 of a radius pair."""
    lo, hi = np.sort(np.asarray(radii, dtype=float))
    return float(hi / lo - 1.0)


# --- systems under test ------------------------------------------------------------


def _with_image_beyond_2efl(system: LensSystem) -> LensSystem:
    import dataclasses

    efl, _bfl = _cardinal(_LAMBDA_UM)
    surfs = list(system.surfaces)
    s_last_gap = sum(abs(s.thickness) for s in surfs[1:-2])  # s of the surface that owns the last gap
    surfs[-2] = dataclasses.replace(surfs[-2], thickness=_IMAGE_S_FACTOR * 2.0 * efl - s_last_gap)
    return dataclasses.replace(system, surfaces=tuple(surfs))


def _tilted(system: LensSystem, tilt_deg: float) -> LensSystem:
    """COORDBRK (tilt about x, PARM 3) inserted as SURF 1 at the old SURF 1 vertex; later surfaces renumbered."""
    import dataclasses

    cb = make_surface(
        1, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, tilt_deg), (4, 0.0), (5, 0.0), (6, 0.0)), thickness=0.0
    )
    rest = [dataclasses.replace(s, index=s.index + 1) for s in system.surfaces[1:]]
    return build_system(
        [system.surfaces[0], cb, *rest],
        name=f"{system.name} (COORDBRK tilt {tilt_deg:g} deg)",
        note=system.note,
        wavelengths_um=system.wavelengths_um,
        primary_wl_index=system.primary_wl_index,
        enpd_mm=system.enpd_mm,
        gcat=system.gcat,
        vers=system.vers,
        source_path=system.source_path,
        encoding=system.encoding,
    )


def _system(variant: str) -> LensSystem:
    key = ("system", variant)
    if key not in _MEMO:
        loaded = _resolve("load_zmx")(_DATA / "zmx" / f"{C['part']}.zmx")
        assert loaded.ok, loaded.message
        system = _with_image_beyond_2efl(loaded.system)
        _MEMO[key] = system if _VARIANTS[variant] == 0.0 else _tilted(system, _VARIANTS[variant])
    return _MEMO[key]  # type: ignore[return-value]


def _laser() -> LaserSource:
    return LaserSource(wl_um=_LAMBDA_UM, w0_mm=(_W_MM, _W_MM), waist_s_mm=0.0, m2=(1.0, 1.0))


def _cache(model: str, variant: str):
    key = ("cache", model, variant)
    if key not in _MEMO:
        glass = _resolve("default_glass_provider")()
        pipeline = _resolve("wave_pipeline")(_system(variant), glass, _laser(), GridSpec(), surface_model=model)
        _MEMO[key] = pipeline.build_cache()
    return _MEMO[key]


def _section(model: str, variant: str, plane: str):
    cache = _cache(model, variant)
    s = _plane_s(plane)
    lo, hi = cache.s_range()
    assert lo <= s <= hi, f"plane {plane} s = {s} outside cache s_range {lo, hi}"
    return cache, cache.at(s), s


def _session_sections(model: str) -> dict[str, object]:
    """Real session on the on-axis system: {plane: SectionResult} at tier "full"; the session is closed after."""
    key = ("session", model)
    if key not in _MEMO:
        import time

        session = _resolve("session")()
        try:
            session.set_system(_system("on_axis"))
            session.set_source(_laser())
            session.set_grid(GridSpec())
            session.set_surface_model(model)
            gen = session.rebuild_cache()
            deadline = time.monotonic() + _CACHE_TIMEOUT_S
            while True:
                st = session.cache_status()
                if st.generation == gen and st.state in ("ready", "failed", "cancelled"):
                    break
                assert time.monotonic() < deadline, f"cache not ready: {st}"
                time.sleep(0.01)
            assert st.state == "ready", st.message
            _MEMO[key] = {p: session.section_at(_plane_s(p), tier="full") for p in _PLANES}
        finally:
            session.close()
    return _MEMO[key]  # type: ignore[return-value]


_CASES = [(m, v, p) for m in _MODELS for v in _VARIANTS for p in _PLANES]
_IDS = [f"{m}-{v}-{p}" for m, v, p in _CASES]


# --- oracle sanity (no implementation needed) ----------------------------------------


@pytest.mark.ac("AC-11")
def test_oracle_cardinal_points_reproduce_ac06_expected_values():
    efl, bfl = _cardinal(_REF_EFL["ref_wl_um"])
    assert efl == pytest.approx(_REF_EFL["expected_efl_mm"], rel=_TOL_REF)
    assert bfl == pytest.approx(_REF_EFL["expected_bfl_mm"], rel=_TOL_REF)


@pytest.mark.ac("AC-11")
def test_oracle_planes_are_ordered_from_glass_to_far_field():
    _r1, t, _n = _lens(_LAMBDA_UM)
    s = [_plane_s(p) for p in _PLANES]
    assert 0.0 < s[0] < t < s[1]
    assert s == sorted(s)


@pytest.mark.ac("AC-11")
def test_oracle_focus_radius_is_the_diffraction_limited_waist():
    efl, _bfl = _cardinal(_LAMBDA_UM)
    w_focus = _oracle_radii(0.0, _plane_s("BFL"))[0]
    assert w_focus == pytest.approx(_LAMBDA_UM * 1e-3 * efl / (np.pi * _W_MM), rel=_TOL)


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize("plane", _SPLIT_PLANES)
def test_oracle_tilt_split_is_inside_the_radius_tolerance_so_a_separate_split_check_is_needed(plane):
    # Premise of the split tests: the on-axis radii already match the tilted oracle within tol_rel.
    s = _plane_s(plane)
    on_axis = np.array(_oracle_radii(0.0, s))
    tilted = np.sort(_oracle_radii(_TILT_DEG, s))
    assert 0.0 < _split(tilted) < _TOL
    assert np.max(np.abs(on_axis / tilted - 1.0)) <= _TOL


@pytest.mark.ac("AC-11")
def test_principal_radii_recover_the_split_of_a_rotated_elliptical_gaussian():
    # Oracle self-check of the frame-independent split measurement: an analytic elliptical Gaussian whose
    # axes are rotated off the grid axes, with the oracle's BFL+zR (sagittal, tangential) radii.
    w_a, w_b = np.sort(_oracle_radii(_TILT_DEG, _plane_s("BFL+zR")))
    c = (np.arange(_CHECK_N) - _CHECK_N // 2) * (2.0 * _CHECK_HALF_W * w_b / _CHECK_N)
    x, y = np.meshgrid(c, c)
    ang = np.radians(_CHECK_ROTATION_DEG)
    u, v = x * np.cos(ang) + y * np.sin(ang), -x * np.sin(ang) + y * np.cos(ang)
    intensity = np.exp(-2.0 * (u**2 / w_a**2 + v**2 / w_b**2))
    measured = _principal_radii(intensity, c[1] - c[0], c[1] - c[0])
    np.testing.assert_allclose(measured, (w_a, w_b), rtol=_CHECK_RTOL)


# --- pipeline: wave section vs ideal ABCD/q section --------------------------------------


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "variant", "plane"), _CASES, ids=_IDS)
def test_wave_section_iso_radius_matches_independent_q_trace(model, variant, plane):
    _cache_obj, field, s = _section(model, variant, plane)
    radii = _resolve("second_moment_radius")(field)
    np.testing.assert_allclose(_measured(variant, radii), _expected(variant, s), rtol=_tol_wave(plane))


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "variant", "plane"), _CASES, ids=_IDS)
def test_ideal_section_radius_matches_independent_q_trace(model, variant, plane):
    cache, field, s = _section(model, variant, plane)
    radii = _iso_radius_intensity(cache.ideal_at(s), field.dx, field.dy)
    np.testing.assert_allclose(_measured(variant, radii), _expected(variant, s), rtol=_TOL)


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "variant", "plane"), _CASES, ids=_IDS)
def test_wave_and_ideal_section_radii_agree_on_the_same_grid(model, variant, plane):
    cache, field, s = _section(model, variant, plane)
    wave = np.asarray(_resolve("second_moment_radius")(field))
    ideal = np.asarray(_iso_radius_intensity(cache.ideal_at(s), field.dx, field.dy))
    np.testing.assert_allclose(_measured(variant, wave), _measured(variant, ideal), rtol=_tol_wave(plane))


_SPLIT_CASES = [(m, p, k) for m in _MODELS for p in _SPLIT_PLANES for k in ("wave", "ideal")]


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "plane", "kind"), _SPLIT_CASES, ids=[f"{m}-{p}-{k}" for m, p, k in _SPLIT_CASES])
def test_tilted_section_shows_the_astigmatic_split_of_the_q_trace(model, plane, kind):
    # [ac11].min_tilt_split_fraction x oracle split; an ignored COORDBRK tilt gives a split of ~0
    cache, field, s = _section(model, "tilt", plane)
    intensity = np.abs(np.asarray(field.u)) ** 2 if kind == "wave" else cache.ideal_at(s)
    measured = _split(_principal_radii(intensity, field.dx, field.dy))
    expected = _split(_oracle_radii(_TILT_DEG, s))
    assert measured >= _MIN_SPLIT_FRACTION * expected, f"{kind} split {measured:.4%} vs oracle {expected:.4%}"


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "variant", "plane"), _CASES, ids=_IDS)
def test_ideal_section_is_sampled_on_the_wave_grid_at_the_requested_plane(model, variant, plane):
    cache, field, s = _section(model, variant, plane)
    assert cache.ideal_at(s).shape == field.u.shape
    assert field.s_mm == pytest.approx(s, abs=_TOL_S)


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize("model", _MODELS)
def test_inside_lens_plane_field_carries_the_glass_index(model):
    _cache_obj, field, _s = _section(model, "on_axis", "inside_lens")
    assert field.n == pytest.approx(_lens(_LAMBDA_UM)[2], abs=_TOL_N)


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize("model", _MODELS)
def test_inside_lens_plane_medium_mask_covers_the_whole_beam(model):
    cache, field, s = _section(model, "on_axis", "inside_lens")
    mask = np.asarray(cache.medium_mask(s))
    ny, nx = mask.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    r = np.hypot(x[None, :], y[:, None])
    beam = r <= 2.0 * max(_oracle_radii(0.0, s))  # 2 w holds 99.97 % of the power
    assert beam.any() and mask[beam].all()


# --- session: the SectionResult pair (wave + ideal on one grid) ------------------------------

_S_CASES = [(m, p) for m in _MODELS for p in _PLANES]
_S_IDS = [f"{m}-{p}" for m, p in _S_CASES]


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "plane"), _S_CASES, ids=_S_IDS)
def test_session_section_pair_radii_agree_within_tolerance(model, plane):
    res = _session_sections(model)[plane]
    np.testing.assert_allclose(res.radius_wave_mm, res.radius_ideal_mm, rtol=_tol_wave(plane))


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "plane"), _S_CASES, ids=_S_IDS)
def test_session_ideal_radius_matches_independent_q_trace(model, plane):
    res = _session_sections(model)[plane]
    np.testing.assert_allclose(res.radius_ideal_mm, _expected("on_axis", _plane_s(plane)), rtol=_TOL)


@pytest.mark.ac("AC-11")
@pytest.mark.parametrize(("model", "plane"), _S_CASES, ids=_S_IDS)
def test_session_section_pair_shares_plane_and_full_grid(model, plane):
    res = _session_sections(model)[plane]
    assert res.s_mm == pytest.approx(_plane_s(plane), abs=_TOL_S)
    assert not any(code == "s_clamped" for code, _msg in res.warnings)
    assert not res.is_preview
    assert res.wave.shape == res.ideal.shape == res.medium_mask.shape


# --- GUI (W6): the pair shown side by side follows the cursor -----------------------------------


def _recording_mock_session():
    from optray.engine.mock import MockSession

    class RecordingSession(MockSession):
        def __init__(self) -> None:
            super().__init__(step_s=0.0)
            self.sections: list = []

        def section_at(self, s_mm, *, tier="auto"):
            res = super().section_at(s_mm, tier=tier)
            self.sections.append(res)
            return res

    return RecordingSession()


def _cursor_planes(session) -> tuple[float, float]:
    lo, hi = session.s_range()
    return lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo)


def _section_view(qtbot, session):
    panel = _resolve("gui.section_view")(parent=None)
    qtbot.addWidget(panel)
    panel.set_session(session)
    panel.show()
    return panel


def _fetched_at(session, s_mm: float) -> bool:
    return any(abs(r.s_mm - s_mm) <= _TOL_S for r in session.sections)


@pytest.mark.ac("AC-11")
@pytest.mark.gui
def test_section_view_fetches_the_wave_ideal_pair_at_the_cursor_s(qtbot):
    session = _recording_mock_session()
    panel = _section_view(qtbot, session)
    s1, s2 = _cursor_planes(session)
    for s in (s1, s2):
        panel.set_current_s(s)
        qtbot.waitUntil(lambda s=s: _fetched_at(session, s), timeout=_GUI_TIMEOUT_MS)
        assert panel.current_s == pytest.approx(s, abs=_TOL_S)
        assert session.sections[-1].s_mm == pytest.approx(panel.current_s, abs=_TOL_S)


@pytest.mark.ac("AC-11")
@pytest.mark.gui
def test_section_view_redraws_both_wave_and_ideal_images_when_the_cursor_moves(qtbot, monkeypatch):
    import pyqtgraph as pg

    session = _recording_mock_session()
    panel = _section_view(qtbot, session)
    s1, s2 = _cursor_planes(session)
    panel.set_current_s(s1)
    qtbot.waitUntil(lambda: _fetched_at(session, s1), timeout=_GUI_TIMEOUT_MS)

    redrawn: list = []
    original = pg.ImageItem.setImage

    def spy(self, *args, **kwargs):
        redrawn.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pg.ImageItem, "setImage", spy)

    def panel_items() -> set[int]:
        out = set()
        for item in redrawn:
            view = item.getViewWidget()
            if view is not None and (view is panel or panel.isAncestorOf(view)):
                out.add(id(item))
        return out

    panel.set_current_s(s2)
    qtbot.waitUntil(lambda: len(panel_items()) >= 2, timeout=_GUI_TIMEOUT_MS)
    assert panel.current_s == pytest.approx(s2, abs=_TOL_S)


@pytest.mark.ac("AC-11")
@pytest.mark.gui
def test_section_view_on_the_real_session_shows_the_full_pair_at_the_focus(qtbot):
    """The panel is attached while the cache builds (it must not block, it polls) and ends up showing the
    session's full-tier wave/ideal pair at the BFL plane, whose radii agree within the AC-11 tolerance."""
    import pyqtgraph as pg

    session = _resolve("session")()
    try:
        session.set_system(_system("on_axis"))
        session.set_source(_laser())
        session.set_grid(GridSpec())
        session.set_surface_model(_MODELS[0])
        session.rebuild_cache()
        panel = _section_view(qtbot, session)
        s = _plane_s("BFL")
        panel.set_current_s(s)
        (layout,) = panel.findChildren(pg.GraphicsLayoutWidget)

        def shows_full_pair() -> bool:
            if session.cache_status().state != "ready":
                return False
            res = session.section_at(s)  # the session LRU serves the panel's own fetch
            images = [i.image for i in layout.scene().items() if isinstance(i, pg.ImageItem) and i.image is not None]
            return (
                not res.is_preview
                and any(np.array_equal(im, res.wave) for im in images)
                and any(np.array_equal(im, res.ideal) for im in images)
            )

        qtbot.waitUntil(shows_full_pair, timeout=int(_CACHE_TIMEOUT_S * 1000))
        res = session.section_at(s)
        assert res.s_mm == pytest.approx(s, abs=_TOL_S)
        assert panel.current_s == pytest.approx(s, abs=_TOL_S)
        np.testing.assert_allclose(res.radius_wave_mm, res.radius_ideal_mm, rtol=_tol_wave("BFL"))
    finally:
        session.close()
