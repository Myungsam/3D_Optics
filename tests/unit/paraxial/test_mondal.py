"""Mondal e1 matrices: book formulas, det = n/n', and the e1 -> e2 conversion."""

from __future__ import annotations

import math
from functools import reduce

import numpy as np
import pytest

from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.paraxial.mondal import (
    element_matrices,
    refraction,
    thick_lens,
    thin_lens,
    to_reduced,
    translation,
)

FLOAT_REL = 1e-12
"""Relative round-off of a few float64 2×2 products (closed-form book results)."""
FLOAT_ABS = 1e-14
"""Absolute round-off for matrix entries that are exactly 0 or O(1) in closed form."""


class _FakeGlass:
    """Only ``indices`` is used by ``element_matrices``."""

    def __init__(self, table: dict[str | None, float]) -> None:
        self._table = table

    def indices(self, system, wl_um):  # noqa: ANN001, ARG002
        return tuple(self._table[s.glass_name] for s in system.surfaces)


def _chain(mats):
    return reduce(lambda acc, m: m @ acc, mats, np.eye(2))


def test_translation_and_thin_lens_entries():
    assert np.array_equal(translation(7.0), [[1.0, 7.0], [0.0, 1.0]])
    assert np.array_equal(thin_lens(50.0), [[1.0, 0.0], [-0.02, 1.0]])
    assert np.array_equal(thin_lens(math.inf), np.eye(2))


def test_refraction_book_eq_1_38_and_det():
    n, n2, r = 1.0, 1.5, 40.0
    m = refraction(n, n2, r)
    assert m[1, 0] == pytest.approx(-(n2 - n) / (n2 * r), rel=FLOAT_REL)
    assert m[1, 1] == pytest.approx(n / n2, rel=FLOAT_REL)
    assert np.linalg.det(m) == pytest.approx(n / n2, rel=FLOAT_REL)
    assert np.array_equal(refraction(1.0, 1.5, math.inf), [[1.0, 0.0], [0.0, 1.0 / 1.5]])


def test_biconvex_thin_lens_makers_formula():
    n, r1, r2 = 1.5, 100.0, -100.0
    m = thick_lens(n, r1, r2, 0.0)
    expected_power = (n - 1.0) * (1.0 / r1 - 1.0 / r2)
    assert m[1, 0] == pytest.approx(-expected_power, rel=FLOAT_REL)
    assert -1.0 / m[1, 0] == pytest.approx(100.0, rel=FLOAT_REL)
    assert np.linalg.det(m) == pytest.approx(1.0, rel=FLOAT_REL)


def test_thick_lens_is_product_and_efl():
    n, r1, r2, t = 1.5168, 50.0, -50.0, 6.0
    m = thick_lens(n, r1, r2, t)
    manual = refraction(n, 1.0, r2) @ translation(t) @ refraction(1.0, n, r1)
    assert np.array_equal(m, manual)
    power = (n - 1.0) * (1 / r1 - 1 / r2 + (n - 1.0) * t / (n * r1 * -r2) * -1.0)
    assert -m[1, 0] == pytest.approx(power, rel=FLOAT_REL)


def test_beam_expander_magnification_f2_over_f1():
    f1, f2 = 25.0, 100.0
    m = thin_lens(f2) @ translation(f1 + f2) @ thin_lens(f1)
    assert m[0, 0] == pytest.approx(-f2 / f1, rel=FLOAT_REL)
    assert m[1, 1] == pytest.approx(-f1 / f2, rel=FLOAT_REL)
    assert m[1, 0] == pytest.approx(0.0, abs=FLOAT_ABS)
    assert np.linalg.det(m) == pytest.approx(1.0, rel=FLOAT_REL)
    # collimated input stays collimated; height scales by |f2/f1|
    assert abs((m @ np.array([1.0, 0.0]))[0]) == pytest.approx(f2 / f1)


def test_beam_shrinker_convex_concave():
    f1, f2 = 100.0, -25.0
    m = thin_lens(f2) @ translation(f1 + f2) @ thin_lens(f1)
    assert m[0, 0] == pytest.approx(-f2 / f1, rel=FLOAT_REL)
    assert 0.0 < m[0, 0] < 1.0
    assert m[1, 0] == pytest.approx(0.0, abs=FLOAT_ABS)
    assert m[1, 1] == pytest.approx(-f1 / f2, rel=FLOAT_REL)


def test_det_is_n_in_over_n_out_and_reduced_det_is_one():
    n_in, n_mid, n_out = 1.0, 1.7, 1.33
    m = refraction(n_mid, n_out, -30.0) @ translation(4.0) @ refraction(n_in, n_mid, 55.0)
    assert np.linalg.det(m) == pytest.approx(n_in / n_out, rel=FLOAT_REL)
    red = to_reduced(m, n_in, n_out)
    assert np.linalg.det(red) == pytest.approx(1.0, rel=FLOAT_REL)


def test_to_reduced_matches_reduced_forms():
    n, n2, r, d = 1.0, 1.5, 40.0, 9.0
    red_r = to_reduced(refraction(n, n2, r), n, n2)
    assert np.allclose(red_r, [[1.0, 0.0], [-(n2 - n) / r, 1.0]], atol=FLOAT_ABS, rtol=0)
    red_t = to_reduced(translation(d), n2, n2)
    assert np.allclose(red_t, [[1.0, d / n2], [0.0, 1.0]], atol=FLOAT_ABS, rtol=0)


def test_to_reduced_identity_in_same_medium_and_thin_lens():
    assert np.allclose(to_reduced(thin_lens(80.0), 1.0, 1.0), thin_lens(80.0), atol=FLOAT_ABS, rtol=0)


def test_concave_mirror_n_prime_minus_n():
    r = 100.0
    m = refraction(1.0, -1.0, r)
    assert m[1, 0] == pytest.approx(-2.0 / r, rel=FLOAT_REL)
    assert m[1, 1] == pytest.approx(-1.0)


def test_element_matrices_biconvex_system():
    surfaces = [
        make_surface(0, thickness=math.inf),
        make_surface(1, curv=1 / 100.0, thickness=3.0, glass_name="G"),
        make_surface(2, curv=-1 / 100.0, thickness=95.0),
        make_surface(3),
    ]
    system = build_system(surfaces)
    glass = _FakeGlass({None: 1.0, "G": 1.5})
    elems = element_matrices(system, 0.55, glass, "y")
    labels = [e[0] for e in elems]
    assert labels == ["S1 refraction", "T1", "S2 refraction", "T2", "S3 refraction"]
    assert [e[2] for e in elems] == [0.0, 0.0, 3.0, 3.0, 98.0]
    total = _chain([e[1] for e in elems])
    assert np.linalg.det(total) == pytest.approx(1.0, rel=FLOAT_REL)
    expected = thick_lens(1.5, 100.0, -100.0, 3.0)
    assert np.allclose(_chain([e[1] for e in elems[:3]]), expected, atol=FLOAT_ABS, rtol=0)
    # reduced chain from the element list has det 1 as well
    red = to_reduced(total, 1.0, 1.0)
    assert np.linalg.det(red) == pytest.approx(1.0, rel=FLOAT_REL)


def test_element_matrices_paraxial_and_cylinder_axes():
    system = build_system(
        [
            make_surface(0, thickness=10.0),
            paraxial_surface(1, 50.0, 20.0),
            make_surface(2, kind="TOROIDAL", curv=1 / 30.0, glass_name="G", thickness=5.0),
            make_surface(3),
        ]
    )
    glass = _FakeGlass({None: 1.0, "G": 1.5})
    y = element_matrices(system, 0.55, glass, "y")
    x = element_matrices(system, 0.55, glass, "x")
    assert y[0][0] == "S1 paraxial"
    assert np.allclose(y[0][1], thin_lens(50.0))
    assert np.allclose(x[0][1], thin_lens(50.0))
    # cylinder: refraction acts only in y
    tor_y = next(m for lab, m, _ in y if lab == "S2 refraction")
    tor_x = next(m for lab, m, _ in x if lab == "S2 refraction")
    assert tor_y[1, 0] == pytest.approx(-0.5 / (1.5 * 30.0), rel=FLOAT_REL)
    assert tor_x[1, 0] == 0.0


def test_element_matrices_mirror_sign():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=-1 / 100.0, is_mirror=True, thickness=-50.0),
            make_surface(2),
        ]
    )
    glass = _FakeGlass({None: 1.0})
    elems = element_matrices(system, 0.55, glass, "y")
    label, m, _ = elems[0]
    assert label == "S1 mirror"
    assert m[1, 1] == pytest.approx(-1.0)
    assert m[1, 0] == pytest.approx(-2.0 / -100.0, rel=FLOAT_REL)
    # image-space medium has index -1; reduced chain det is 1
    total = _chain([e[1] for e in elems])
    assert np.linalg.det(total) == pytest.approx(-1.0, rel=FLOAT_REL)
    assert np.linalg.det(to_reduced(total, 1.0, -1.0)) == pytest.approx(1.0, rel=FLOAT_REL)


# --- agreement with paraxial.reduced (e2), finding R3 MED-2 ---------------------------------


def _agree_glass():
    return _FakeGlass({None: 1.0, "G": 1.5})


def _assert_e1_converts_to_reduced(system, axis):
    """Element by element: same count and s, and to_reduced(e1) equals the reduced matrix."""
    from optray.paraxial.reduced import element_matrices as reduced_matrices

    glass = _agree_glass()
    e1 = element_matrices(system, 0.55, glass, axis)
    e2 = reduced_matrices(system, 0.55, glass, axis)
    assert len(e1) == len(e2)
    n = 1.0
    for (label, m1, s1), (_, m2, s2) in zip(e1, e2, strict=True):
        n_out = n / np.linalg.det(m1)
        assert s1 == s2, label
        assert np.allclose(to_reduced(m1, n, n_out), m2, atol=FLOAT_ABS, rtol=0), label
        n = n_out


def test_toroidal_x_curvature_is_one_over_parm1_like_reduced():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, "TOROIDAL", curv=0.0, parm=((1, 50.0),), thickness=3.0, glass_name="G"),
            make_surface(2, thickness=10.0),
            make_surface(3),
        ]
    )
    x = element_matrices(system, 0.55, _agree_glass(), "x")
    assert x[0][1][1, 0] == pytest.approx(-0.5 / (1.5 * 50.0), rel=FLOAT_REL)
    _assert_e1_converts_to_reduced(system, "x")
    _assert_e1_converts_to_reduced(system, "y")


def test_coordbrk_gives_an_identity_element_like_reduced():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1 / 40.0, thickness=2.0, glass_name="G"),
            make_surface(2, "COORDBRK", thickness=5.0),
            make_surface(3, curv=-1 / 40.0, thickness=30.0),
            make_surface(4),
        ]
    )
    _assert_e1_converts_to_reduced(system, "y")


def test_infinite_inner_gap_raises_like_reduced():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=math.inf),
            make_surface(2, thickness=5.0),
            make_surface(3),
        ]
    )
    with pytest.raises(ValueError):
        element_matrices(system, 0.55, _agree_glass(), "y")


def test_infinite_image_gap_is_kept_like_reduced():
    """W7 core M1: the image gap may be infinite (Edmund ball lenses); e1 and e2 list the same labels and s."""
    from optray.paraxial.reduced import element_matrices as reduced_matrices

    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=2.0, thickness=1.0, glass_name="G", is_stop=True),
            make_surface(2, curv=-2.0, thickness=math.inf),
            make_surface(3),
        ]
    )
    e1 = element_matrices(system, 0.55, _agree_glass(), "y")
    e2 = reduced_matrices(system, 0.55, _agree_glass(), "y")
    assert [r[2] for r in e1] == [r[2] for r in e2] == [0.0, 0.0, 1.0, 1.0, math.inf]
    assert e1[3][1][0, 1] == math.inf and e1[3][1][1, 1] == 1.0


def test_paraxial_zero_focal_length_raises_value_error():
    system = build_system([make_surface(0, thickness=math.inf), paraxial_surface(1, 0.0, 10.0), make_surface(2)])
    with pytest.raises(ValueError):
        element_matrices(system, 0.55, _agree_glass(), "y")
