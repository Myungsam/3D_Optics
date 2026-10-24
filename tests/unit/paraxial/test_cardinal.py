"""paraxial/cardinal: cardinal points and conjugates from hand-built reduced matrices (AC-6, AC-22)."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.glass_types import GlassRecord
from optray.contracts.zmx_types import build_system, make_surface
from optray.glass.formulas import refractive_index

_DATA = Path(__file__).parents[2] / "data"
_CONSTANTS = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))

FLOAT_REL = 1e-12
"""Relative round-off of a few float64 2×2 products (closed-form results)."""
FLOAT_ABS_MM = 1e-12
"""Absolute round-off (mm) for positions that are exactly 0 in closed form."""
ROUNDED_CONST_ABS_MM = 5e-4
"""Half a unit of the 3rd decimal: the [ac22] H′ / image constants are quoted to 3–4 decimals."""
POWER_ROUNDOFF_REL = 1e-15
"""A few ulps of relative error, as accumulated by a ZMX CURV/glass index chain."""
FAR_OBJECT_MM = 1e9
"""Object distance standing in for infinity."""
FAR_OBJECT_REL = 1e-6
"""A 1e9 mm object images f²/1e9 mm past the focus: about f/1e9 relative, ≪ 1e-6 for f ≲ 200 mm."""

# LA1131 (tests/data/zmx/LA1131.zmx): R1 = 1/0.03883495..., t = 5.34, flat second face.
_C1 = 3.883495145631069700e-002
_T = 5.34
LA1131_DISZ2 = 4.420486329487e1  # ZMX image distance, not the paraxial BFL (46.305)
_N_5876 = 1.5168
_N_1064 = 1.506635
# AL100200G (tests/data/zmx/AL100200G.zmx): SURF 1 DISZ.
AL100200G_CT = 19.0
# 45-089 (tests/data/zmx/45-089.zmx): CURV and DISZ of SURF 1..3.
_45089_CURV = (2.421307506053269887e-01, -4.237288135593220151e-01, -4.608294930875579676e-02)
_45089_T = (1.97, 1.03, 4.3455217039572123)

_RECORDS = {
    e["record"]["name"]: GlassRecord(**e["record"])
    for e in json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
}


class _FixtureGlass:
    """``indices`` from glass_fixture.json records via the real dispersion formulas; air = 1 and a
    mirror repeats the medium before it (positive, D4)."""

    def indices(self, system, wl_um):
        out: list[float] = []
        for s in system.surfaces:
            if s.is_mirror:
                out.append(out[-1] if out else 1.0)
            elif s.glass_name is None:
                out.append(1.0)
            else:
                out.append(float(refractive_index(_RECORDS[s.glass_name], wl_um)))
        return tuple(out)


class _Glass:
    """Only ``indices`` is used by cardinal.py."""

    def __init__(self, media: tuple[float, ...]):
        self._media = media

    def indices(self, system, wl_um):
        return self._media


def _system(n_surfaces: int):
    """Object, ``n_surfaces − 2`` real surfaces and the image surface (labels as in reduced.py)."""
    return build_system([make_surface(i) for i in range(n_surfaces)])


def _image_elements(last: int, s_back: float, gap: float) -> list:
    """The trailing ``gap<last−1>-<last>`` and image ``S<last>`` that cardinal.py must ignore."""
    return [
        (f"gap{last - 1}-{last}", np.array([[1.0, gap], [0.0, 1.0]]), s_back),
        (f"S{last}", np.eye(2), s_back + gap),
    ]


def _la1131(n: float):
    """(system, glass, element fn) with hand-built e2 matrices: S1, gap, S2, gap, image."""
    elements = [
        ("S1", np.array([[1.0, 0.0], [-(n - 1.0) * _C1, 1.0]]), 0.0),
        ("gap1-2", np.array([[1.0, _T / n], [0.0, 1.0]]), 0.0),
        ("S2", np.array([[1.0, 0.0], [0.0, 1.0]]), _T),
        *_image_elements(3, _T, LA1131_DISZ2),
    ]
    return _system(4), _Glass((1.0, n, 1.0, 1.0)), lambda *_: elements


def _thin(f: float):
    elements = [("S1", np.array([[1.0, 0.0], [-1.0 / f, 1.0]]), 0.0), *_image_elements(2, 0.0, f)]
    return _system(3), _Glass((1.0, 1.0, 1.0)), lambda *_: elements


@pytest.mark.ac("AC-6")
def test_la1131_cardinal_points_5876():
    from optray.paraxial.cardinal import cardinal_points

    c = _CONSTANTS["ac06"]["LA1131"]
    tol = _CONSTANTS["ac06"]["tol_rel_self_consistency"]
    system, glass, fn = _la1131(_N_5876)
    card = cardinal_points(system, 0.5876, glass, "y", element_matrices=fn)
    assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
    assert card.bfl_mm == pytest.approx(c["expected_bfl_mm"], rel=tol)
    # H' lies 3.5206 mm before V2 (V2 at s = 5.34); H = FFL + EFL from V1
    assert _T - card.hp_s_mm == pytest.approx(
        _CONSTANTS["ac22"]["h_prime_before_v2_mm_at_5876"], abs=ROUNDED_CONST_ABS_MM
    )
    assert card.hp_s_mm == pytest.approx(_T + card.bfl_mm - card.efl_mm, rel=FLOAT_REL)
    assert card.ffl_mm == pytest.approx(card.h_s_mm - card.efl_mm, rel=FLOAT_REL)
    assert (card.axis, card.wl_um) == ("y", 0.5876)


@pytest.mark.ac("AC-22")
def test_la1131_conjugate_1064_not_thin_lens():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    c = _CONSTANTS["ac22"]
    system, glass, fn = _la1131(_N_1064)
    card = cardinal_points(system, 1.064, glass, element_matrices=fn)
    assert _T - card.hp_s_mm == pytest.approx(c["h_prime_before_v2_mm_at_1064"], abs=ROUNDED_CONST_ABS_MM)

    s_img, mag = conjugate(system, 1.064, glass, -c["override_object_before_v1_mm"], element_matrices=fn)
    # the 57.648 constant is rounded to 3 decimals; tol_rel applies to the Gauss/trace cross-checks
    assert s_img - _T == pytest.approx(c["image_after_v2_mm"], abs=ROUNDED_CONST_ABS_MM)
    assert abs((s_img - _T) - c["thin_lens_image_mm"]) > 1.0

    # (a) Gauss formula with H and H' (air both sides): 1/s' = 1/s + 1/f
    s = -c["override_object_before_v1_mm"] - card.h_s_mm
    s_prime = 1.0 / (1.0 / s + 1.0 / card.efl_mm)
    assert s_img == pytest.approx(card.hp_s_mm + s_prime, rel=c["tol_rel"])
    assert mag == pytest.approx(s_prime / s, rel=c["tol_rel"])


@pytest.mark.ac("AC-6")
def test_thin_lens_converges_at_plus_f():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    system, glass, fn = _thin(100.0)
    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert card.efl_mm == pytest.approx(100.0, rel=FLOAT_REL)
    assert card.bfl_mm == pytest.approx(100.0, rel=FLOAT_REL)
    assert card.ffl_mm == pytest.approx(-100.0, rel=FLOAT_REL)
    assert card.h_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)
    assert card.hp_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)

    s_img, mag = conjugate(system, 0.55, glass, -200.0, element_matrices=fn)
    assert s_img == pytest.approx(200.0, rel=FLOAT_REL)
    assert mag == pytest.approx(-1.0, rel=FLOAT_REL)
    # object far away images at +f ("converging f = 100 mm focuses at +100 mm")
    s_far, _ = conjugate(system, 0.55, glass, -FAR_OBJECT_MM, element_matrices=fn)
    assert s_far == pytest.approx(100.0, rel=FAR_OBJECT_REL)


@pytest.mark.ac("AC-6")
def test_object_at_front_focus_images_at_infinity():
    from optray.paraxial.cardinal import conjugate

    system, glass, fn = _thin(100.0)
    s_img, mag = conjugate(system, 0.55, glass, -100.0, element_matrices=fn)
    assert math.isinf(s_img) and math.isinf(mag)


@pytest.mark.ac("AC-6")
def test_afocal_system_has_infinite_efl():
    from optray.paraxial.cardinal import cardinal_points, conjugate

    f1, f2 = 50.0, 20.0  # Keplerian beam reducer
    elements = [
        ("S1", np.array([[1.0, 0.0], [-1.0 / f1, 1.0]]), 0.0),
        ("gap", np.array([[1.0, f1 + f2], [0.0, 1.0]]), 0.0),
        ("S2", np.array([[1.0, 0.0], [-1.0 / f2, 1.0]]), f1 + f2),
        *_image_elements(3, f1 + f2, f2),
    ]
    system, glass = _system(4), _Glass((1.0, 1.0, 1.0, 1.0))

    def fn(*_):
        return elements

    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert math.isinf(card.efl_mm) and math.isinf(card.bfl_mm) and math.isinf(card.ffl_mm)
    assert math.isnan(card.h_s_mm) and math.isnan(card.hp_s_mm)

    # afocal conjugates still work: magnification is -f2/f1 for every object distance
    _, mag = conjugate(system, 0.55, glass, -30.0, element_matrices=fn)
    assert mag == pytest.approx(-f2 / f1, rel=FLOAT_REL)


@pytest.mark.ac("AC-6")
def test_afocal_detection_is_relative_to_element_powers():
    """A micro Kepler relay (f ≈ 1–4 µm, powers ~1e6 /mm) with a few ulps (POWER_ROUNDOFF_REL) of
    error in the second power: C ≈ 2e-10 /mm is far above an absolute 1e-12 /mm but ~1e-16 of the
    element powers, so the relay is afocal, not an EFL of ~−4e9 mm."""
    from optray.paraxial.cardinal import cardinal_points

    f1, f2 = 1e-5 * 3 / 7, 1e-5 * 1 / 7
    p2 = (1.0 / f2) * (1.0 + POWER_ROUNDOFF_REL)
    elements = [
        ("S1", np.array([[1.0, 0.0], [-1.0 / f1, 1.0]]), 0.0),
        ("gap1-2", np.array([[1.0, f1 + f2], [0.0, 1.0]]), 0.0),
        ("S2", np.array([[1.0, 0.0], [-p2, 1.0]]), f1 + f2),
        *_image_elements(3, f1 + f2, f2),
    ]
    system, glass = _system(4), _Glass((1.0, 1.0, 1.0, 1.0))
    card = cardinal_points(system, 0.55, glass, element_matrices=lambda *_: elements)
    assert math.isinf(card.efl_mm) and math.isnan(card.hp_s_mm)


@pytest.mark.ac("AC-6")
def test_immersed_system_uses_object_and_image_indices():
    """Thin refracting surface from air into n = 1.5, R = 30: f' = n'R/(n'-n), f = nR/(n'-n)."""
    from optray.paraxial.cardinal import cardinal_points, nodal_points

    n, r = 1.5, 30.0
    elements = [("S1", np.array([[1.0, 0.0], [-(n - 1.0) / r, 1.0]]), 0.0), *_image_elements(2, 0.0, r / n)]
    system, glass = _system(3), _Glass((1.0, n, n))

    def fn(*_):
        return elements

    card = cardinal_points(system, 0.55, glass, element_matrices=fn)
    assert card.efl_mm == pytest.approx(r / (n - 1.0), rel=FLOAT_REL)
    assert card.bfl_mm == pytest.approx(n * r / (n - 1.0), rel=FLOAT_REL)
    assert card.ffl_mm == pytest.approx(-r / (n - 1.0), rel=FLOAT_REL)
    assert card.h_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)
    assert card.hp_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)
    # both principal planes sit at the vertex; the nodal point is at the centre of curvature
    n_pt, n_prime = nodal_points(system, 0.55, glass, element_matrices=fn)
    assert n_pt == pytest.approx(r, rel=FLOAT_REL)
    assert n_prime == pytest.approx(r, rel=FLOAT_REL)


@pytest.mark.ac("AC-6")
def test_concave_mirror_through_reduced_focuses_at_half_radius_downstream():
    """Concave R = −80 mirror (ZMX: CURV −1/80, DISZ −40 after it) through the real
    ``reduced.element_matrices``: in unfolded s the focus is 40 mm past the vertex, H′ is at the
    vertex, and an object 100 mm before it images 66.67 mm past it (1/s′ = 1/f − 1/100)."""
    from optray.paraxial.cardinal import cardinal_points, conjugate, nodal_points

    r, s_obj = -80.0, -100.0
    f = -r / 2.0
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1.0 / r, thickness=-f, is_mirror=True, is_stop=True),
            make_surface(2),
        ]
    )
    glass = _FixtureGlass()
    card = cardinal_points(system, 0.55, glass)
    assert card.efl_mm == pytest.approx(f, rel=FLOAT_REL)
    assert card.bfl_mm == pytest.approx(f, rel=FLOAT_REL)
    assert card.hp_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)
    assert card.h_s_mm == pytest.approx(0.0, abs=FLOAT_ABS_MM)
    # unfolded frame: the vertex preserves the unfolded ray slope, so N = N′ = vertex
    assert nodal_points(system, 0.55, glass) == pytest.approx((0.0, 0.0), abs=FLOAT_ABS_MM)

    s_img, mag = conjugate(system, 0.55, glass, s_obj)
    s_prime = 1.0 / (1.0 / f - 1.0 / -s_obj)
    assert s_img == pytest.approx(s_prime, rel=FLOAT_REL)
    assert mag == pytest.approx(-s_prime / -s_obj, rel=FLOAT_REL)


def _real_system(surfaces) -> tuple[object, _FixtureGlass]:
    return build_system(surfaces), _FixtureGlass()


@pytest.mark.ac("AC-6")
def test_la1131_with_image_surface_bfl_from_last_real_vertex():
    """LA1131 as in the ZMX (image surface after DISZ 2 = 44.2, not the paraxial BFL) through the
    real reduced matrices and N-BK7 from glass_fixture.json: BFL is measured from V2, not from
    the image plane, and H′ is absolute s (D19)."""
    from optray.paraxial.cardinal import cardinal_points, conjugate

    c = _CONSTANTS["ac06"]["LA1131"]
    tol = _CONSTANTS["ac06"]["tol_rel_self_consistency"]
    system, glass = _real_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=_C1, thickness=_T, glass_name="N-BK7", is_stop=True),
            make_surface(2, thickness=LA1131_DISZ2),
            make_surface(3),
        ]
    )
    card = cardinal_points(system, c["ref_wl_um"], glass)
    assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
    assert card.bfl_mm == pytest.approx(c["expected_bfl_mm"], rel=tol)
    assert _T - card.hp_s_mm == pytest.approx(
        _CONSTANTS["ac22"]["h_prime_before_v2_mm_at_5876"], abs=ROUNDED_CONST_ABS_MM
    )
    assert card.h_s_mm == pytest.approx(card.ffl_mm + card.efl_mm, rel=FLOAT_REL)
    # an object at infinity images at V2 + BFL, independent of the image surface position
    s_far, _ = conjugate(system, c["ref_wl_um"], glass, -FAR_OBJECT_MM)
    assert s_far == pytest.approx(_T + card.bfl_mm, rel=FAR_OBJECT_REL)


@pytest.mark.ac("AC-6")
def test_al100200g_like_with_image_surface():
    from optray.paraxial.cardinal import cardinal_points

    c = _CONSTANTS["ac06"]["AL100200G"]
    tol = _CONSTANTS["ac06"]["tol_rel_self_consistency"]
    system, glass = _real_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                "EVENASPH",
                curv=c["surf1_curv_per_mm"],
                conic=-1.0,
                thickness=AL100200G_CT,
                glass_name="N-BK7",
                is_stop=True,
            ),
            make_surface(2, thickness=c["surf2_disz_mm"]),
            make_surface(3),
        ]
    )
    card = cardinal_points(system, c["ref_wl_um"], glass)
    assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
    assert card.bfl_mm == pytest.approx(c["expected_bfl_mm"], rel=tol)
    assert card.hp_s_mm == pytest.approx(AL100200G_CT + card.bfl_mm - card.efl_mm, rel=FLOAT_REL)


@pytest.mark.ac("AC-6")
def test_45_089_like_with_image_surface():
    from optray.paraxial.cardinal import cardinal_points

    c = _CONSTANTS["ac06"]["45-089"]
    tol = _CONSTANTS["ac06"]["tol_rel_self_consistency"]
    system, glass = _real_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=_45089_CURV[0], thickness=_45089_T[0], glass_name="N-BAF10", is_stop=True),
            make_surface(2, curv=_45089_CURV[1], thickness=_45089_T[1], glass_name="N-SF10"),
            make_surface(3, curv=_45089_CURV[2], thickness=_45089_T[2]),
            make_surface(4),
        ]
    )
    card = cardinal_points(system, c["ref_wl_um"], glass)
    assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
    assert card.bfl_mm == pytest.approx(c["bfl_mm"], rel=tol)


@pytest.mark.ac("AC-6")
def test_empty_element_list_raises():
    from optray.paraxial.cardinal import cardinal_points

    system, glass, _ = _thin(100.0)
    with pytest.raises(ValueError):
        cardinal_points(system, 0.55, glass, element_matrices=lambda *_: [])


@pytest.mark.ac("AC-6")
def test_system_without_real_surface_raises():
    """Only the object and image surfaces: nothing is left once the image elements are dropped."""
    from optray.paraxial.cardinal import cardinal_points

    system = build_system([make_surface(0, thickness=math.inf), make_surface(1)])
    with pytest.raises(ValueError):
        cardinal_points(system, 0.55, _FixtureGlass())


def test_ball_lens_with_an_infinite_image_distance_has_the_ball_lens_efl():
    """W7 core M1 (Edmund 67-380..387, 391..396: ``SURF 2 DISZ INFINITY``): the image gap is dropped, so the paraxial
    data exist; EFL = nD/(4(n−1)) and BFL = EFL − D/2 (the reviewer measured 0.7953 mm with a finite gap)."""
    from optray.paraxial.cardinal import cardinal_points

    n, d = 1.4585, 1.0
    out = []
    for gap in (math.inf, 7.0):
        system = build_system(
            [
                make_surface(0, thickness=math.inf),
                make_surface(1, curv=2.0 / d, thickness=d, glass_name="G", is_stop=True),
                make_surface(2, curv=-2.0 / d, thickness=gap),
                make_surface(3),
            ]
        )
        out.append(cardinal_points(system, 0.5876, _Glass((1.0, n, 1.0, 1.0))))
    card, finite = out
    assert card.efl_mm == pytest.approx(n * d / (4.0 * (n - 1.0)), rel=FLOAT_REL)
    assert card.bfl_mm == pytest.approx(card.efl_mm - d / 2.0, rel=FLOAT_REL)
    assert card == finite
