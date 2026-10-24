"""Tests for ``optray.paraxial.reduced.element_matrices`` (e2 reduced matrices)."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.paraxial import reduced
from optray.paraxial.reduced import element_matrices

N_BK7_588 = 1.516798  # LA1131 nominal index at 587.6 nm
N_BK7_532 = 1.519473  # N-BK7 at 532 nm (AL100200G)

_AC06 = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))["ac06"]
ROUNDED_CONST_ABS_MM = 5e-3
"""Half a unit of the 2nd decimal: N_BK7_588 is quoted to 6 decimals, so EFL/BFL agree with the
[ac06] 3-decimal values only to ~1e-3 mm."""
AL100200G_EFL_REL = _AC06["tol_rel_self_consistency"]
"""SURF 2 DISZ and N-BK7 at 532 nm are the design values, so EFL is 200.000 to self-consistency."""
FLOAT_ABS = 1e-12
"""Round-off of a few float64 2×2 products (det, exact zeros)."""


class FakeGlass:
    """Minimal GlassProvider stand-in: ``indices`` only, from a name -> index map."""

    def __init__(self, table: dict[str, float]) -> None:
        self.table = table

    def indices(self, system, wl_um):  # noqa: ANN001
        out: list[float] = []
        prev = 1.0
        for s in system.surfaces:
            if s.is_mirror:
                n = prev
            elif s.glass_name is None:
                n = 1.0
            else:
                n = self.table[s.glass_name]
            out.append(n)
            prev = n
        return tuple(out)


def _system_matrix(mats):
    total = np.eye(2)
    for _, m, _s in mats:
        total = m @ total
    return total


def _la1131():
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1 / 25.75, thickness=5.34, glass_name="N-BK7", is_stop=True),
            make_surface(2, thickness=0.0),
            make_surface(3),
        ]
    )


def test_la1131_efl_bfl():
    mats = element_matrices(_la1131(), 0.5875618, FakeGlass({"N-BK7": N_BK7_588}), "y")
    m = _system_matrix(mats)
    efl = -1.0 / m[1, 0]
    bfl = -m[0, 0] / m[1, 0]
    assert efl == pytest.approx(_AC06["LA1131"]["expected_efl_mm"], abs=ROUNDED_CONST_ABS_MM)
    assert bfl == pytest.approx(_AC06["LA1131"]["expected_bfl_mm"], abs=ROUNDED_CONST_ABS_MM)
    assert np.linalg.det(m) == pytest.approx(1.0, abs=FLOAT_ABS)


def test_la1131_structure_and_s():
    mats = element_matrices(_la1131(), 0.5875618, FakeGlass({"N-BK7": N_BK7_588}), "y")
    assert [label for label, _, _ in mats] == ["S1", "gap1-2", "S2", "gap2-3", "S3"]
    assert mats[0][2] == 0.0
    assert mats[2][2] == pytest.approx(5.34)
    np.testing.assert_allclose(mats[1][1], [[1.0, 5.34 / N_BK7_588], [0.0, 1.0]])
    for _, m, _s in mats:
        assert m.shape == (2, 2)
        assert np.linalg.det(m) == pytest.approx(1.0, abs=FLOAT_ABS)


def test_al100200g_efl():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                "EVENASPH",
                curv=9.625146704175739643e-03,
                conic=-1.0,
                thickness=19.0,
                glass_name="N-BK7",
                is_stop=True,
            ),
            make_surface(2, thickness=187.49632606588858),
            make_surface(3),
        ]
    )
    m = _system_matrix(element_matrices(system, 0.532, FakeGlass({"N-BK7": N_BK7_532}), "y"))
    assert -1.0 / m[1, 0] == pytest.approx(_AC06["AL100200G"]["expected_efl_mm"], rel=AL100200G_EFL_REL)
    assert np.linalg.det(m) == pytest.approx(1.0, abs=FLOAT_ABS)


def test_plane_parallel_plate_is_translation():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=10.0, glass_name="N-BK7"),
            make_surface(2, thickness=5.0),
            make_surface(3),
        ]
    )
    m = _system_matrix(element_matrices(system, 0.55, FakeGlass({"N-BK7": 1.5}), "y"))
    np.testing.assert_allclose(m, [[1.0, 10.0 / 1.5 + 5.0], [0.0, 1.0]], atol=FLOAT_ABS)


def test_toroidal_axes_differ():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, "TOROIDAL", curv=0.01, parm=((1, 0.0),), thickness=3.0, glass_name="N-BK7"),
            make_surface(2, thickness=0.0),
            make_surface(3),
        ]
    )
    glass = FakeGlass({"N-BK7": 1.5})
    my = element_matrices(system, 0.55, glass, "y")[0][1]
    mx = element_matrices(system, 0.55, glass, "x")[0][1]
    np.testing.assert_allclose(my, [[1.0, 0.0], [-0.5 * 0.01, 1.0]])
    np.testing.assert_allclose(mx, np.eye(2))


def test_toroidal_x_curvature_from_rotation_radius():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, "TOROIDAL", curv=0.0, parm=((1, 50.0),), thickness=3.0, glass_name="N-BK7"),
            make_surface(2),
        ]
    )
    mx = element_matrices(system, 0.55, FakeGlass({"N-BK7": 1.5}), "x")[0][1]
    np.testing.assert_allclose(mx, [[1.0, 0.0], [-0.5 / 50.0, 1.0]])


def test_mirror_reduced_power_and_negative_gap():
    # R = -100 (concave toward the light): C = 2c = -0.02; after the mirror n = -1, DISZ < 0.
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=-0.01, thickness=-40.0, is_mirror=True),
            make_surface(2),
        ]
    )
    mats = element_matrices(system, 0.55, FakeGlass({}), "y")
    np.testing.assert_allclose(mats[0][1], [[1.0, 0.0], [-0.02, 1.0]])
    np.testing.assert_allclose(mats[1][1], [[1.0, 40.0], [0.0, 1.0]])
    assert mats[1][2] == 0.0
    assert np.linalg.det(_system_matrix(mats)) == pytest.approx(1.0)


def test_paraxial_uses_paraxial_element_abcd(monkeypatch):
    calls = []

    def fake_abcd(surface):
        calls.append(surface.index)
        return np.array([[1.0, 0.0], [-1.0 / 100.0, 1.0]])

    monkeypatch.setattr(reduced, "abcd", fake_abcd)
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 100.0, 100.0),
            make_surface(2),
        ]
    )
    mats = element_matrices(system, 0.55, FakeGlass({}), "y")
    assert calls == [1]
    m = _system_matrix(mats)
    # converging f = 100 mm lens: parallel rays focus 100 mm behind it
    assert m[0, 0] == pytest.approx(0.0, abs=FLOAT_ABS)
    assert -1.0 / m[1, 0] == pytest.approx(100.0)


def test_paraxial_zero_focal_length_raises_value_error():
    system = build_system([make_surface(0, thickness=math.inf), paraxial_surface(1, 0.0, 10.0), make_surface(2)])
    with pytest.raises(ValueError):
        element_matrices(system, 0.55, FakeGlass({}), "y")


def test_infinite_inner_gap_rejected():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=math.inf),
            make_surface(2, thickness=5.0),
            make_surface(3),
        ]
    )
    with pytest.raises(ValueError):
        element_matrices(system, 0.55, FakeGlass({}), "y")


BALL_N = 1.4585  # C79-80 (fused silica) near n_d
BALL_D_MM = 1.0  # Edmund 67-380: R = ±0.5 mm


def _ball(image_gap: float):
    """A ball lens (Edmund 67-380 shape) with the image surface ``image_gap`` past its back vertex."""
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=2.0 / BALL_D_MM, thickness=BALL_D_MM, glass_name="G", is_stop=True),
            make_surface(2, curv=-2.0 / BALL_D_MM, thickness=image_gap),
            make_surface(3),
        ]
    )


def test_infinite_image_gap_is_the_last_translation():
    """W7 core M1: ``SURF 2 DISZ INFINITY`` (14 Edmund ball lenses) is the image gap, not an inner one: it comes back
    as an infinite translation at its start and the image surface at s = inf; every earlier element is unchanged."""
    glass = FakeGlass({"G": BALL_N})
    inf_rows = element_matrices(_ball(math.inf), 0.55, glass, "y")
    finite_rows = element_matrices(_ball(10.0), 0.55, glass, "y")
    assert [r[0] for r in inf_rows] == ["S1", "gap1-2", "S2", "gap2-3", "S3"]
    for (la, ma, sa), (lb, mb, sb) in zip(inf_rows[:3], finite_rows[:3], strict=True):
        assert (la, sa) == (lb, sb)
        np.testing.assert_array_equal(ma, mb)
    label, gap, s_gap = inf_rows[3]
    assert s_gap == BALL_D_MM and gap[0, 1] == math.inf
    np.testing.assert_array_equal(gap[[0, 1, 1], [0, 0, 1]], [1.0, 0.0, 1.0])
    assert inf_rows[4][2] == math.inf


R2_TERMS = [  # (kind, parm with an r² / y² coefficient, the axis whose curvature it adds to)
    ("EVENASPH", ((1, 1.0e-3),), "y"),  # α1 r²
    ("ODDASPHE", ((2, 1.0e-3),), "y"),  # β2 r²
    ("TOROIDAL", ((1, 0.0), (2, 1.0e-3)), "y"),  # α1 y² of the y profile (PARM 1 = rotation radius, 0 = cylinder)
]


@pytest.mark.parametrize(("kind", "parm", "axis"), R2_TERMS)
def test_r2_polynomial_term_is_part_of_the_vertex_curvature(kind, parm, axis):
    """W7 core L4 (lead decision): the vertex curvature is c + 2·a₂ for an r² (TOROIDAL: y²) coefficient a₂, so the
    paraxial EFL equals the real-ray EFL of a near-axis ray (ACL3026: 26.40402 → 26.39824 mm = its real-ray EFL)."""
    from optray.contracts.optics_types import RayBundle
    from optray.paraxial.cardinal import cardinal_points
    from optray.trace.tracer import trace

    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, kind, curv=1 / 50.0, parm=parm, thickness=4.0, glass_name="G", is_stop=True),
            make_surface(2, thickness=40.0),
            make_surface(3),
        ]
    )
    glass = FakeGlass({"G": 1.5})
    c_eff = 1 / 50.0 + 2.0 * 1.0e-3
    assert reduced.axis_curvature(system.surfaces[1], axis) == pytest.approx(c_eff, rel=1e-15)
    h = 1e-4
    res = trace(system, RayBundle(pos=np.array([[0.0, h, -1.0]]), dir=np.array([[0.0, 0.0, 1.0]]), wl_um=0.55), glass)
    d = res.dir[2, 0]
    real_efl = -h * d[2] / d[1]
    efl = cardinal_points(system, 0.55, glass, axis).efl_mm
    assert efl == pytest.approx(real_efl, rel=1e-6)
    assert efl == pytest.approx(1.0 / (0.5 * c_eff), rel=1e-12)  # thin-surface power (n − 1)·c_eff, flat back
