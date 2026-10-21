"""paraxial/cardinal: cardinal points and conjugates from hand-built reduced matrices (AC-6, AC-22)."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.zmx_types import build_system, make_surface

_CONSTANTS = tomllib.loads(
    (Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8")
)

# LA1131 (tests/data/zmx/LA1131.zmx): R1 = 1/0.03883495..., t = 5.34, flat second face.
_C1 = 3.883495145631069700e-002
_T = 5.34
_N_5876 = 1.5168
_N_1064 = 1.506635


class _Glass:
    """Only ``indices`` is used by cardinal.py."""

    def __init__(self, media: tuple[float, ...]):
        self._media = media

    def indices(self, system, wl_um):
        return self._media


def _system(n_surfaces: int, mirror_at: int | None = None):
    surfaces = [make_surface(i, is_mirror=(i == mirror_at)) for i in range(n_surfaces)]
    return build_system(surfaces)


def _la1131(n: float):
    """(system, glass, element fn) with hand-built e2 matrices: S1, gap, S2."""
    elements = [
        ("S1", np.array([[1.0, 0.0], [-(n - 1.0) * _C1, 1.0]]), 0.0),
        ("gap1-2", np.array([[1.0, _T / n], [0.0, 1.0]]), 0.0),
        ("S2", np.array([[1.0, 0.0], [0.0, 1.0]]), _T),
    ]
    return _system(3), _Glass((1.0, n, 1.0)), lambda *_: elements


def _thin(f: float):
    elements = [("S1", np.array([[1.0, 0.0], [-1.0 / f, 1.0]]), 0.0)]
    return _system(2), _Glass((1.0, 1.0)), lambda *_: elements


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_la1131_cardinal_points_5876():
    from optray.paraxial.cardinal import cardinal_points

    c = _CONSTANTS["ac06"]["LA1131"]
    tol = _CONSTANTS["ac06"]["tol_rel_self_consistency"]
    system, glass, fn = _la1131(_N_5876)
    card = cardinal_points(system, 0.5876, glass, "y", element_matrices=fn)
    assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
    assert card.bfl_mm == pytest.approx(c["expected_bfl_mm"], rel=tol)
    # H' lies 3.5206 mm before V2 (V2 at s = 5.34); H = FFL + EFL from V1
    assert _T - card.hp_s_mm == pytest.approx(_CONSTANTS["ac22"]["h_prime_before_v2_mm_at_5876"], abs=5e-4)
    assert card.hp_s_mm == pytest.approx(_T + card.bfl_mm - card.efl_mm, rel=1e-12)
    assert card.ffl_mm == pytest.approx(card.h_s_mm - card.efl_mm, rel=1e-12)
    assert (card.axis, card.wl_um) == ("y", 0.5876)


@pytest.mark.ac("AC-22")
@pytest.mark.wip
def test_la1131_conjugate_1064_not_thin_lens():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    c = _CONSTANTS["ac22"]
    system, glass, fn = _la1131(_N_1064)
    card = cardinal_points(system, 1.064, glass, element_matrices=fn)
    assert _T - card.hp_s_mm == pytest.approx(c["h_prime_before_v2_mm_at_1064"], abs=5e-4)

    s_img, mag = conjugate(
        system, 1.064, glass, -c["override_object_before_v1_mm"], element_matrices=fn
    )
    # the 57.648 constant is rounded to 3 decimals; tol_rel applies to the Gauss/trace cross-checks
    assert s_img - _T == pytest.approx(c["image_after_v2_mm"], abs=5e-4)
    assert abs((s_img - _T) - c["thin_lens_image_mm"]) > 1.0

    # (a) Gauss formula with H and H' (air both sides): 1/s' = 1/s + 1/f
    s = -c["override_object_before_v1_mm"] - card.h_s_mm
    s_prime = 1.0 / (1.0 / s + 1.0 / card.efl_mm)
    assert s_img == pytest.approx(card.hp_s_mm + s_prime, rel=c["tol_rel"])
    assert mag == pytest.approx(s_prime / s, rel=c["tol_rel"])


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_thin_lens_converges_at_plus_f():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    system, glass, fn = _thin(100.0)
    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert card.efl_mm == pytest.approx(100.0, rel=1e-12)
    assert card.bfl_mm == pytest.approx(100.0, rel=1e-12)
    assert card.ffl_mm == pytest.approx(-100.0, rel=1e-12)
    assert card.h_s_mm == pytest.approx(0.0, abs=1e-12)
    assert card.hp_s_mm == pytest.approx(0.0, abs=1e-12)

    s_img, mag = conjugate(system, 0.55, glass, -200.0, element_matrices=fn)
    assert s_img == pytest.approx(200.0, rel=1e-12)
    assert mag == pytest.approx(-1.0, rel=1e-12)
    # object far away images at +f ("converging f = 100 mm focuses at +100 mm")
    s_far, _ = conjugate(system, 0.55, glass, -1e9, element_matrices=fn)
    assert s_far == pytest.approx(100.0, rel=1e-6)


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_object_at_front_focus_images_at_infinity():
    from optray.paraxial.cardinal import conjugate

    system, glass, fn = _thin(100.0)
    s_img, mag = conjugate(system, 0.55, glass, -100.0, element_matrices=fn)
    assert math.isinf(s_img) and math.isinf(mag)


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_afocal_system_has_infinite_efl():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    f1, f2 = 50.0, 20.0  # Keplerian beam reducer
    elements = [
        ("S1", np.array([[1.0, 0.0], [-1.0 / f1, 1.0]]), 0.0),
        ("gap", np.array([[1.0, f1 + f2], [0.0, 1.0]]), 0.0),
        ("S2", np.array([[1.0, 0.0], [-1.0 / f2, 1.0]]), f1 + f2),
    ]
    system, glass = _system(3), _Glass((1.0, 1.0, 1.0))

    def fn(*_):
        return elements

    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert math.isinf(card.efl_mm) and math.isinf(card.bfl_mm) and math.isinf(card.ffl_mm)
    assert math.isnan(card.h_s_mm) and math.isnan(card.hp_s_mm)

    # afocal conjugates still work: magnification is -f2/f1 for every object distance
    _, mag = conjugate(system, 0.55, glass, -30.0, element_matrices=fn)
    assert mag == pytest.approx(-f2 / f1, rel=1e-12)


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_immersed_system_uses_object_and_image_indices():
    """Thin refracting surface from air into n = 1.5, R = 30: f' = n'R/(n'-n), f = nR/(n'-n)."""
    from optray.paraxial.cardinal import cardinal_points, nodal_points

    n, r = 1.5, 30.0
    elements = [("S1", np.array([[1.0, 0.0], [-(n - 1.0) / r, 1.0]]), 0.0)]
    system, glass = _system(2), _Glass((1.0, n))

    def fn(*_):
        return elements

    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert card.efl_mm == pytest.approx(r / (n - 1.0), rel=1e-12)
    assert card.bfl_mm == pytest.approx(n * r / (n - 1.0), rel=1e-12)
    assert card.ffl_mm == pytest.approx(-r / (n - 1.0), rel=1e-12)
    assert card.h_s_mm == pytest.approx(0.0, abs=1e-12)
    assert card.hp_s_mm == pytest.approx(0.0, abs=1e-12)
    # both principal planes sit at the vertex; the nodal point is at the centre of curvature
    n_pt, n_prime = nodal_points(system, 0.55, glass, element_matrices=fn)
    assert n_pt == pytest.approx(r, rel=1e-12)
    assert n_prime == pytest.approx(r, rel=1e-12)


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_concave_mirror_back_focus_is_half_radius():
    from optray.paraxial.cardinal import cardinal_points

    r = 80.0
    elements = [("S1", np.array([[1.0, 0.0], [2.0 / r, 1.0]]), 0.0)]
    system, glass = _system(2, mirror_at=1), _Glass((1.0, 1.0))

    def fn(*_):
        return elements

    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert card.bfl_mm == pytest.approx(r / 2.0, rel=1e-12)
    assert abs(card.efl_mm) == pytest.approx(r / 2.0, rel=1e-12)


@pytest.mark.ac("AC-6")
@pytest.mark.wip
def test_empty_element_list_raises():
    from optray.paraxial.cardinal import cardinal_points

    system, glass, _ = _thin(100.0)
    with pytest.raises(ValueError):
        cardinal_points(system, 0.55, glass, element_matrices=lambda *_: [])
