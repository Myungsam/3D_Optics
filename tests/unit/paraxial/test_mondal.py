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
    assert m[1, 0] == pytest.approx(-(n2 - n) / (n2 * r), rel=1e-14)
    assert m[1, 1] == pytest.approx(n / n2, rel=1e-14)
    assert np.linalg.det(m) == pytest.approx(n / n2, rel=1e-14)
    assert np.array_equal(refraction(1.0, 1.5, math.inf), [[1.0, 0.0], [0.0, 1.0 / 1.5]])


def test_biconvex_thin_lens_makers_formula():
    n, r1, r2 = 1.5, 100.0, -100.0
    m = thick_lens(n, r1, r2, 0.0)
    expected_power = (n - 1.0) * (1.0 / r1 - 1.0 / r2)
    assert m[1, 0] == pytest.approx(-expected_power, rel=1e-13)
    assert -1.0 / m[1, 0] == pytest.approx(100.0, rel=1e-13)
    assert np.linalg.det(m) == pytest.approx(1.0, rel=1e-13)


def test_thick_lens_is_product_and_efl():
    n, r1, r2, t = 1.5168, 50.0, -50.0, 6.0
    m = thick_lens(n, r1, r2, t)
    manual = refraction(n, 1.0, r2) @ translation(t) @ refraction(1.0, n, r1)
    assert np.array_equal(m, manual)
    power = (n - 1.0) * (1 / r1 - 1 / r2 + (n - 1.0) * t / (n * r1 * -r2) * -1.0)
    assert -m[1, 0] == pytest.approx(power, rel=1e-12)


def test_beam_expander_magnification_f2_over_f1():
    f1, f2 = 25.0, 100.0
    m = thin_lens(f2) @ translation(f1 + f2) @ thin_lens(f1)
    assert m[0, 0] == pytest.approx(-f2 / f1, rel=1e-13)
    assert m[1, 1] == pytest.approx(-f1 / f2, rel=1e-13)
    assert m[1, 0] == pytest.approx(0.0, abs=1e-15)
    assert np.linalg.det(m) == pytest.approx(1.0, rel=1e-13)
    # collimated input stays collimated; height scales by |f2/f1|
    assert abs((m @ np.array([1.0, 0.0]))[0]) == pytest.approx(f2 / f1)


def test_beam_shrinker_convex_concave():
    f1, f2 = 100.0, -25.0
    m = thin_lens(f2) @ translation(f1 + f2) @ thin_lens(f1)
    assert m[0, 0] == pytest.approx(-f2 / f1, rel=1e-13)
    assert 0.0 < m[0, 0] < 1.0
    assert m[1, 0] == pytest.approx(0.0, abs=1e-15)
    assert m[1, 1] == pytest.approx(-f1 / f2, rel=1e-13)


def test_det_is_n_in_over_n_out_and_reduced_det_is_one():
    n_in, n_mid, n_out = 1.0, 1.7, 1.33
    m = (
        refraction(n_mid, n_out, -30.0)
        @ translation(4.0)
        @ refraction(n_in, n_mid, 55.0)
    )
    assert np.linalg.det(m) == pytest.approx(n_in / n_out, rel=1e-13)
    red = to_reduced(m, n_in, n_out)
    assert np.linalg.det(red) == pytest.approx(1.0, rel=1e-13)


def test_to_reduced_matches_reduced_forms():
    n, n2, r, d = 1.0, 1.5, 40.0, 9.0
    red_r = to_reduced(refraction(n, n2, r), n, n2)
    assert np.allclose(red_r, [[1.0, 0.0], [-(n2 - n) / r, 1.0]], atol=1e-14, rtol=0)
    red_t = to_reduced(translation(d), n2, n2)
    assert np.allclose(red_t, [[1.0, d / n2], [0.0, 1.0]], atol=1e-14, rtol=0)


def test_to_reduced_identity_in_same_medium_and_thin_lens():
    assert np.allclose(to_reduced(thin_lens(80.0), 1.0, 1.0), thin_lens(80.0), atol=1e-15, rtol=0)


def test_concave_mirror_n_prime_minus_n():
    r = 100.0
    m = refraction(1.0, -1.0, r)
    assert m[1, 0] == pytest.approx(-2.0 / r, rel=1e-14)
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
    assert np.linalg.det(total) == pytest.approx(1.0, rel=1e-13)
    expected = thick_lens(1.5, 100.0, -100.0, 3.0)
    assert np.allclose(_chain([e[1] for e in elems[:3]]), expected, atol=1e-14, rtol=0)
    # reduced chain from the element list has det 1 as well
    red = to_reduced(total, 1.0, 1.0)
    assert np.linalg.det(red) == pytest.approx(1.0, rel=1e-13)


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
    assert tor_y[1, 0] == pytest.approx(-0.5 / (1.5 * 30.0), rel=1e-13)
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
    assert m[1, 0] == pytest.approx(-2.0 / -100.0, rel=1e-13)
    # image-space medium has index -1; reduced chain det is 1
    total = _chain([e[1] for e in elems])
    assert np.linalg.det(total) == pytest.approx(-1.0, rel=1e-13)
    assert np.linalg.det(to_reduced(total, 1.0, -1.0)) == pytest.approx(1.0, rel=1e-13)
