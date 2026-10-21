"""Decision (e): Mondal e1 ``[y, θ]`` vs reduced e2 ``[y, n·θ]`` ABCD conventions (plan §2.3(e) L246–262).

e2 is the internal standard (``paraxial/reduced.py``); e1 is the unreduced form of
``Ray_and_Matrix_Optics.pdf`` (``paraxial/mondal.py``), refraction ``[[1, 0], [−Δn/(n′R), n/n′]]``
with det = n/n′. The conversion is ``M_e2 = diag(1, n_out)·M_e1·diag(1, 1/n_in)``.

Checks (tolerances from ac_constants ``[decisions.abcd_conventions]``):

- conversion error ≤ ``tol_conversion``; det(M_e1) = n_in/n_out; det(M_e2) = 1;
- w(z) from the e1 physical q and from the e2 reduced q̂ = q/n agree to ``tol_rel_wz_e1_vs_e2``;
- the concave-mirror sign of PDF eq. 1.32 (reflection is n′ = −n in both forms);
- cases: free space (air and glass), a curved refracting interface, a thick lens (LA1131) and a
  thin lens (ideal matrix and a zero-thickness two-surface lens).

``test_reference_*`` use an in-test reference only. ``test_impl_*`` resolve the pinned
``ENTRYPOINTS`` names (``element_matrices``, ``element_matrices_e1``, ``mondal_to_reduced``) lazily
and compare them with that reference. Gaussian q uses D18 (Siegman): ``1/q = 1/R − i·λ/(π·w²)``,
Im q > 0.
"""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassRecord, GlassResolution, ResolutionStep
from optray.contracts.zmx_types import build_system, make_surface

_CONST = tomllib.loads((Path(__file__).parents[1] / "data" / "ac_constants.toml").read_text("utf8"))
TOL_CONV = _CONST["decisions"]["abcd_conventions"]["tol_conversion"]
TOL_WZ = _CONST["decisions"]["abcd_conventions"]["tol_rel_wz_e1_vs_e2"]

# Case inputs (not tolerances): LA1131 from tests/data/zmx/LA1131.zmx, N-BK7 at nd.
WL_UM = 0.5875618
WL_MM = WL_UM * 1e-3
N_BK7 = 1.5168
LA1131_CURV = 3.883495145631069700e-002  # R = 25.75 mm
LA1131_CT = 5.34
LA1131_BACK = 4.420486329487e1


# --- In-test reference -------------------------------------------------------------


def _free_e1(d: float) -> np.ndarray:
    return np.array([[1.0, d], [0.0, 1.0]])


def _free_e2(d: float, n: float) -> np.ndarray:
    return np.array([[1.0, d / n], [0.0, 1.0]])


def _refract_e1(c: float, n: float, n2: float) -> np.ndarray:
    """Mondal eq. 1.38 with c = 1/R: ``[[1, 0], [−Δn/(n′R), n/n′]]``."""
    return np.array([[1.0, 0.0], [-(n2 - n) * c / n2, n / n2]])


def _refract_e2(c: float, n: float, n2: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-(n2 - n) * c, 1.0]])


def _thin(f: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])


def _ref_to_reduced(m: np.ndarray, n_in: float, n_out: float) -> np.ndarray:
    return np.diag([1.0, n_out]) @ m @ np.diag([1.0, 1.0 / n_in])


# A step is ("free", d, n), ("refract", c, n, n′) or ("thin", f, n); e1/e2 are built independently.
def _step_e1(step: tuple) -> np.ndarray:
    kind = step[0]
    if kind == "free":
        return _free_e1(step[1])
    if kind == "refract":
        return _refract_e1(*step[1:])
    return _thin(step[1])


def _step_e2(step: tuple) -> np.ndarray:
    kind = step[0]
    if kind == "free":
        return _free_e2(step[1], step[2])
    if kind == "refract":
        return _refract_e2(*step[1:])
    return _thin(step[1])


def _step_media(step: tuple) -> tuple[float, float]:
    if step[0] == "refract":
        return step[2], step[3]
    return step[2], step[2]


def _product(mats: list[np.ndarray]) -> np.ndarray:
    """System matrix ``M = Mₙ ⋯ M₂ M₁`` (elements in propagation order)."""
    out = np.eye(2)
    for m in mats:
        out = m @ out
    return out


def _apply_q(m: np.ndarray, q: complex) -> complex:
    return (m[0, 0] * q + m[0, 1]) / (m[1, 0] * q + m[1, 1])


def _w_e1(q: complex, n: float) -> float:
    """Physical q in medium n: ``1/q = 1/R − i·λ0/(π·n·w²)``."""
    return math.sqrt(-WL_MM / (math.pi * n * (1.0 / q).imag))


def _w_e2(q_hat: complex) -> float:
    """Reduced q̂ = q/n: ``1/q̂ = n/R − i·λ0/(π·w²)``."""
    return math.sqrt(-WL_MM / (math.pi * (1.0 / q_hat).imag))


def _q_in(w0: float, z0: float, n: float) -> complex:
    """Physical q at distance z0 after a waist w0 in medium n."""
    return complex(z0, math.pi * w0**2 * n / WL_MM)


def _mat_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


CASES: dict[str, list[tuple]] = {
    "free_space_air": [("free", 40.0, 1.0)],
    "free_space_glass": [("free", 12.0, N_BK7)],
    "curved_interface": [("refract", LA1131_CURV, 1.0, N_BK7), ("free", 30.0, N_BK7)],
    "thick_lens_LA1131": [
        ("refract", LA1131_CURV, 1.0, N_BK7),
        ("free", LA1131_CT, N_BK7),
        ("refract", 0.0, N_BK7, 1.0),
        ("free", LA1131_BACK, 1.0),
    ],
    "thin_lens": [("thin", 100.0, 1.0), ("free", 150.0, 1.0)],
    "thin_lens_two_surfaces": [
        ("refract", 1 / 50.0, 1.0, N_BK7),
        ("free", 0.0, N_BK7),
        ("refract", -1 / 50.0, N_BK7, 1.0),
        ("free", 120.0, 1.0),
    ],
}
CASE_IDS = list(CASES)


# --- Reference-only checks ----------------------------------------------------------


@pytest.mark.parametrize("case", CASE_IDS)
def test_reference_each_element_converts_e1_to_e2(case):
    for step in CASES[case]:
        n_in, n_out = _step_media(step)
        assert _mat_err(_ref_to_reduced(_step_e1(step), n_in, n_out), _step_e2(step)) <= TOL_CONV, step


@pytest.mark.parametrize("case", CASE_IDS)
def test_reference_system_matrix_converts_e1_to_e2(case):
    steps = CASES[case]
    n_first, n_last = _step_media(steps[0])[0], _step_media(steps[-1])[1]
    m1 = _product([_step_e1(s) for s in steps])
    m2 = _product([_step_e2(s) for s in steps])
    assert _mat_err(_ref_to_reduced(m1, n_first, n_last), m2) <= TOL_CONV


@pytest.mark.parametrize("case", CASE_IDS)
def test_reference_e1_det_is_n_in_over_n_out(case):
    steps = CASES[case]
    for step in steps:
        n_in, n_out = _step_media(step)
        assert abs(np.linalg.det(_step_e1(step)) - n_in / n_out) <= TOL_CONV, step
    n_first, n_last = _step_media(steps[0])[0], _step_media(steps[-1])[1]
    assert abs(np.linalg.det(_product([_step_e1(s) for s in steps])) - n_first / n_last) <= TOL_CONV


@pytest.mark.parametrize("case", CASE_IDS)
def test_reference_e2_det_is_one(case):
    for step in CASES[case]:
        assert abs(np.linalg.det(_step_e2(step)) - 1.0) <= TOL_CONV, step


def _sampled_w(steps: list[tuple], q_phys: complex, n0: float) -> list[tuple[float, float]]:
    """(w via e1, w via e2) at the input, after every element, and at quarter points of each gap."""
    q1, q2, n = q_phys, q_phys / n0, n0
    out = [(_w_e1(q1, n), _w_e2(q2))]
    for step in steps:
        if step[0] == "free":
            for frac in (0.25, 0.5, 0.75):
                sub = (step[0], step[1] * frac, step[2])
                out.append((_w_e1(_apply_q(_step_e1(sub), q1), n), _w_e2(_apply_q(_step_e2(sub), q2))))
        q1, q2 = _apply_q(_step_e1(step), q1), _apply_q(_step_e2(step), q2)
        n = _step_media(step)[1]
        out.append((_w_e1(q1, n), _w_e2(q2)))
    return out


@pytest.mark.parametrize("case", CASE_IDS)
@pytest.mark.parametrize(
    ("w0", "z0"), [(1.0, -50.0), (0.05, 0.0), (0.3, 20.0)], ids=["w1_conv", "w005_waist", "w03_div"]
)
def test_reference_wz_e1_equals_e2(case, w0, z0):
    steps = CASES[case]
    n0 = _step_media(steps[0])[0]
    for w_e1, w_e2 in _sampled_w(steps, _q_in(w0, z0, n0), n0):
        assert abs(w_e1 - w_e2) <= TOL_WZ * w_e2


@pytest.mark.parametrize("case", ["free_space_air", "free_space_glass"])
def test_reference_free_space_wz_matches_gaussian_formula(case):
    (step,) = CASES[case]
    d, n = step[1], step[2]
    w0, z0 = 0.05, -3.0
    z_r = math.pi * w0**2 * n / WL_MM
    for z in np.linspace(0.0, d, 9):
        expected = w0 * math.sqrt(1.0 + ((z0 + z) / z_r) ** 2)
        q1 = _apply_q(_free_e1(z), _q_in(w0, z0, n))
        q2 = _apply_q(_free_e2(z, n), _q_in(w0, z0, n) / n)
        assert abs(_w_e1(q1, n) - expected) <= TOL_WZ * expected
        assert abs(_w_e2(q2) - expected) <= TOL_WZ * expected


def test_reference_flat_interface_keeps_beam_continuous_into_glass():
    """Waist w0 at z1 before a flat air→glass face: at depth z2, w = w0·√(1 + ((z1 + z2/n)/zR_air)²)."""
    w0, z1, z2 = 0.05, 4.0, 9.0
    z_r_air = math.pi * w0**2 / WL_MM
    steps = [("refract", 0.0, 1.0, N_BK7), ("free", z2, N_BK7)]
    w_e1, w_e2 = _sampled_w(steps, _q_in(w0, z1, 1.0), 1.0)[-1]
    expected = w0 * math.sqrt(1.0 + ((z1 + z2 / N_BK7) / z_r_air) ** 2)
    assert abs(w_e1 - expected) <= TOL_WZ * expected
    assert abs(w_e2 - expected) <= TOL_WZ * expected


def test_reference_two_surface_thin_lens_equals_thin_lens_matrix():
    steps = CASES["thin_lens_two_surfaces"][:3]
    f = 1.0 / ((N_BK7 - 1.0) * (1 / 50.0 - (-1 / 50.0)))  # lensmaker, zero thickness
    assert _mat_err(_product([_step_e1(s) for s in steps]), _thin(f)) <= TOL_CONV
    assert _mat_err(_product([_step_e2(s) for s in steps]), _thin(f)) <= TOL_CONV


def test_reference_LA1131_efl_bfl_match_thick_lens_formula():
    """Plano-convex, curved side first: EFL = R/(n−1), BFL = EFL − CT/n (e2: EFL = −1/C, BFL = −A/C)."""
    m2 = _product([_step_e2(s) for s in CASES["thick_lens_LA1131"][:3]])
    efl = (1.0 / LA1131_CURV) / (N_BK7 - 1.0)
    assert abs(-1.0 / m2[1, 0] - efl) <= TOL_CONV * efl
    assert abs(-m2[0, 0] / m2[1, 0] - (efl - LA1131_CT / N_BK7)) <= TOL_CONV * efl


def test_reference_curved_interface_focuses_collimated_ray_at_n2R_over_dn():
    depth = N_BK7 * (1.0 / LA1131_CURV) / (N_BK7 - 1.0)
    for steps in (
        [_refract_e1(LA1131_CURV, 1.0, N_BK7), _free_e1(depth)],
        [_refract_e2(LA1131_CURV, 1.0, N_BK7), _free_e2(depth, N_BK7)],
    ):
        assert abs(_product(steps)[0, 0]) <= TOL_CONV


def test_reference_converging_f100_lens_puts_the_waist_downstream():
    """D18 sign check: f = +100 mm focuses a (nearly) collimated beam at +f/(1 + (f/zR)²) ≈ +100 mm."""
    f, w0 = 100.0, 2.0
    z_r = math.pi * w0**2 / WL_MM
    q = _apply_q(_thin(f), _q_in(w0, 0.0, 1.0))
    z_waist = -q.real  # distance after the lens where Re q = 0
    expected = f / (1.0 + (f / z_r) ** 2)
    assert q.imag > 0.0
    assert z_waist > 99.0
    assert abs(z_waist - expected) <= TOL_WZ * expected


# Reflection (both forms): n′ = −n. Concave toward the light means the centre is upstream: R < 0.
MIRROR_R = -100.0


def test_reference_mirror_e1_det_and_conversion_to_e2():
    m1 = _refract_e1(1 / MIRROR_R, 1.0, -1.0)
    m2 = _refract_e2(1 / MIRROR_R, 1.0, -1.0)
    assert abs(np.linalg.det(m1) - (-1.0)) <= TOL_CONV  # det = n/n′
    assert abs(np.linalg.det(m2) - 1.0) <= TOL_CONV
    assert _mat_err(_ref_to_reduced(m1, 1.0, -1.0), m2) <= TOL_CONV


def test_reference_concave_mirror_matches_pdf_eq_1_32():
    """Eq. 1.32: ``[[1, 0], [1/f, 1]]`` with f = −R/2 for the concave mirror. It equals e1 with the
    incident angle counted with the opposite sign, ``M_1.32 = M_e1·diag(1, −1)``; e2 then has
    C = −1/f < 0 (converging)."""
    f = -MIRROR_R / 2.0
    m132 = np.array([[1.0, 0.0], [1.0 / f, 1.0]])
    m1 = _refract_e1(1 / MIRROR_R, 1.0, -1.0)
    m2 = _refract_e2(1 / MIRROR_R, 1.0, -1.0)
    assert f > 0.0
    assert _mat_err(m1 @ np.diag([1.0, -1.0]), m132) <= TOL_CONV
    assert abs(m2[1, 0] - (-1.0 / f)) <= TOL_CONV


def test_reference_concave_mirror_focuses_at_half_radius_upstream():
    """ZMX: DISZ after a mirror is negative. With n′ = −1 the gap B = d/n′ is positive, and a
    collimated ray reaches the axis at d = R/2."""
    d = MIRROR_R / 2.0
    m2 = _free_e2(d, -1.0) @ _refract_e2(1 / MIRROR_R, 1.0, -1.0)
    m1 = _free_e1(d) @ _refract_e1(1 / MIRROR_R, 1.0, -1.0)
    assert abs(m2[0, 0]) <= TOL_CONV
    assert abs(m1[0, 0]) <= TOL_CONV


# --- Implementations (pinned ENTRYPOINTS, imported lazily) ---------------------------


def _entry(key: str):
    target = ENTRYPOINTS[key]
    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        pytest.fail(f"{key} -> {target} is not importable ({exc}); this decision test must be green at I1")
    return getattr(module, attr)


class _FakeGlass:
    """GlassProvider with fixed indices by name (air = 1; after a mirror, the medium before it)."""

    def __init__(self, table: dict[str, float]) -> None:
        self._table = table

    def resolve(self, glass_name, *, gcat=(), glas_fields=(), surface_index=None):
        n = self._table.get(glass_name)
        if n is None:
            return GlassResolution(glass_name, "missing", ResolutionStep.UNRESOLVED, None, "fake")
        record = GlassRecord(glass_name, "MODEL", "fake", "conrady", (n, 0.0, 0.0), (0.3, 2.5))
        return GlassResolution(glass_name, "exact", ResolutionStep.CATALOG_EXACT, record, "fake")

    def index(self, resolution, wl_um):
        if resolution.record is None:
            raise ValueError(f"no record for {resolution.requested_name}")
        return self._table[resolution.requested_name]

    def indices(self, system, wl_um):
        out: list[float] = []
        for s in system.surfaces:
            if s.is_mirror:
                out.append(out[-1] if out else 1.0)
            else:
                out.append(1.0 if s.glass_name is None else self._table[s.glass_name])
        return tuple(out)


GLASS = _FakeGlass({"N-BK7": N_BK7})


def _obj():
    return make_surface(0, thickness=math.inf)


# Surface lists; surface 0 is the object at infinity, the last one is the image.
SYSTEMS: dict[str, list] = {
    "free_space_air": [_obj(), make_surface(1, thickness=40.0, is_stop=True), make_surface(2)],
    "free_space_plate": [
        _obj(),
        make_surface(1, thickness=12.0, glass_name="N-BK7", is_stop=True),
        make_surface(2, thickness=20.0),
        make_surface(3),
    ],
    "curved_interface": [  # image inside the glass: no exit refraction
        _obj(),
        make_surface(1, curv=LA1131_CURV, thickness=30.0, glass_name="N-BK7", is_stop=True),
        make_surface(2, glass_name="N-BK7"),
    ],
    "thick_lens_LA1131": [
        _obj(),
        make_surface(1, curv=LA1131_CURV, thickness=LA1131_CT, glass_name="N-BK7", is_stop=True),
        make_surface(2, thickness=LA1131_BACK),
        make_surface(3),
    ],
    "thin_lens_two_surfaces": [
        _obj(),
        make_surface(1, curv=1 / 50.0, thickness=0.0, glass_name="N-BK7", is_stop=True),
        make_surface(2, curv=-1 / 50.0, thickness=120.0),
        make_surface(3),
    ],
}
SYSTEM_IDS = list(SYSTEMS)


def _system(name: str):
    return build_system(SYSTEMS[name], name=name, wavelengths_um=(WL_UM,))


def _reference_candidates(system, convention: str) -> list[np.ndarray]:
    """Reference system matrix from the surface-1 vertex to the last surface before the image,
    with and without the trailing gap (whether that gap is an element is not contractual)."""
    n = GLASS.indices(system, WL_UM)
    mats: list[np.ndarray] = []
    last = len(system.surfaces) - 2
    for i in range(1, last + 1):
        s = system.surfaces[i]
        refr = _refract_e2 if convention == "e2" else _refract_e1
        mats.append(refr(s.curv, n[i - 1], n[i]))
        if i < last:
            mats.append(_free_e2(s.thickness, n[i]) if convention == "e2" else _free_e1(s.thickness))
    core = _product(mats)
    back = system.surfaces[last]
    gap = _free_e2(back.thickness, n[last]) if convention == "e2" else _free_e1(back.thickness)
    return [core, gap @ core]


def _impl_lists(name: str):
    system = _system(name)
    e2 = _entry("element_matrices")(system, WL_UM, GLASS, "y")
    e1 = _entry("element_matrices_e1")(system, WL_UM, GLASS, "y")
    return system, e1, e2


def _media_chain(e1) -> list[float]:
    """Medium index before each element and after the last, from det(M_e1) = n_in/n_out (air in)."""
    n = [1.0]
    for _, m, _ in e1:
        n.append(n[-1] / float(np.linalg.det(np.asarray(m, dtype=float))))
    return n


@pytest.mark.parametrize("case", CASE_IDS)
def test_impl_to_reduced_matches_reference_per_element(case):
    to_reduced = _entry("mondal_to_reduced")
    for step in CASES[case]:
        n_in, n_out = _step_media(step)
        got = np.asarray(to_reduced(_step_e1(step), n_in, n_out), dtype=float)
        assert _mat_err(got, _step_e2(step)) <= TOL_CONV, step


def test_impl_to_reduced_on_mirror_and_arbitrary_matrix():
    to_reduced = _entry("mondal_to_reduced")
    mirror = np.asarray(to_reduced(_refract_e1(1 / MIRROR_R, 1.0, -1.0), 1.0, -1.0), dtype=float)
    assert _mat_err(mirror, _refract_e2(1 / MIRROR_R, 1.0, -1.0)) <= TOL_CONV
    m = np.array([[0.7, 12.5], [-0.031, 1.9]])
    got = np.asarray(to_reduced(m, 1.3, 1.7), dtype=float)
    assert _mat_err(got, _ref_to_reduced(m, 1.3, 1.7)) <= TOL_CONV


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_impl_e1_and_e2_lists_have_matching_elements(name):
    _, e1, e2 = _impl_lists(name)
    assert len(e1) == len(e2) > 0
    for (_, m1, s1), (_, m2, s2) in zip(e1, e2, strict=True):
        assert np.shape(m1) == np.shape(m2) == (2, 2)
        assert abs(s1 - s2) <= TOL_CONV * max(1.0, abs(s2))


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_impl_e2_elements_have_unit_det(name):
    _, _, e2 = _impl_lists(name)
    for label, m, _ in e2:
        assert abs(np.linalg.det(np.asarray(m, dtype=float)) - 1.0) <= TOL_CONV, label


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_impl_e1_det_chain_ends_in_image_medium(name):
    system, e1, _ = _impl_lists(name)
    n_image = GLASS.indices(system, WL_UM)[len(system.surfaces) - 2]
    assert abs(_media_chain(e1)[-1] - n_image) <= TOL_CONV * n_image


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_impl_each_element_converts_e1_to_e2(name):
    _, e1, e2 = _impl_lists(name)
    to_reduced = _entry("mondal_to_reduced")
    n = _media_chain(e1)
    for i, ((label, m1, _), (_, m2, _)) in enumerate(zip(e1, e2, strict=True)):
        m1 = np.asarray(m1, dtype=float)
        m2 = np.asarray(m2, dtype=float)
        assert _mat_err(_ref_to_reduced(m1, n[i], n[i + 1]), m2) <= TOL_CONV, label
        assert _mat_err(np.asarray(to_reduced(m1, n[i], n[i + 1]), dtype=float), m2) <= TOL_CONV, label


@pytest.mark.parametrize("name", SYSTEM_IDS)
@pytest.mark.parametrize(("convention", "key"), [("e2", "element_matrices"), ("e1", "element_matrices_e1")])
def test_impl_system_matrix_matches_reference(name, convention, key):
    system = _system(name)
    got = _product([np.asarray(m, dtype=float) for _, m, _ in _entry(key)(system, WL_UM, GLASS, "y")])
    errs = [_mat_err(got, ref) for ref in _reference_candidates(system, convention)]
    assert min(errs) <= TOL_CONV, (got, errs)


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_impl_wz_e1_equals_e2_after_every_element(name):
    _, e1, e2 = _impl_lists(name)
    n = _media_chain(e1)
    q1 = _q_in(1.0, -50.0, 1.0)
    q2 = q1
    for i, ((label, m1, _), (_, m2, _)) in enumerate(zip(e1, e2, strict=True)):
        q1 = _apply_q(np.asarray(m1, dtype=float), q1)
        q2 = _apply_q(np.asarray(m2, dtype=float), q2)
        w1, w2 = _w_e1(q1, n[i + 1]), _w_e2(q2)
        assert abs(w1 - w2) <= TOL_WZ * w2, label


def test_impl_reduced_concave_mirror_reflects_with_negative_index():
    """e2 reflection is n′ = −n (det 1): a concave mirror R = −100 mm has C = −1/50 mm⁻¹."""
    system = build_system(
        [
            _obj(),
            make_surface(1, curv=1 / MIRROR_R, thickness=MIRROR_R / 2.0, is_mirror=True, is_stop=True),
            make_surface(2),
        ],
        name="concave_mirror",
        wavelengths_um=(WL_UM,),
    )
    e2 = _entry("element_matrices")(system, WL_UM, GLASS, "y")
    mats = [np.asarray(m, dtype=float) for _, m, _ in e2]
    for m in mats:
        assert abs(np.linalg.det(m) - 1.0) <= TOL_CONV
    got = _product(mats)
    mirror = _refract_e2(1 / MIRROR_R, 1.0, -1.0)
    candidates = [mirror, _free_e2(MIRROR_R / 2.0, -1.0) @ mirror]
    assert min(_mat_err(got, ref) for ref in candidates) <= TOL_CONV, got
