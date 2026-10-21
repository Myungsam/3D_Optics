"""Tests for ``optray.paraxial.reduced.element_matrices`` (e2 reduced matrices)."""

from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.paraxial.reduced import element_matrices

N_BK7_588 = 1.516798  # LA1131 nominal index at 587.6 nm
N_BK7_532 = 1.519473  # N-BK7 at 532 nm (AL100200G)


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
    assert efl == pytest.approx(49.826, abs=5e-3)
    assert bfl == pytest.approx(46.305, abs=5e-3)
    assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)


def test_la1131_structure_and_s():
    mats = element_matrices(_la1131(), 0.5875618, FakeGlass({"N-BK7": N_BK7_588}), "y")
    assert [label for label, _, _ in mats] == ["S1", "gap1-2", "S2", "gap2-3", "S3"]
    assert mats[0][2] == 0.0
    assert mats[2][2] == pytest.approx(5.34)
    np.testing.assert_allclose(mats[1][1], [[1.0, 5.34 / N_BK7_588], [0.0, 1.0]])
    for _, m, _s in mats:
        assert m.shape == (2, 2)
        assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)


def test_al100200g_efl():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, "EVENASPH", curv=9.625146704175739643e-03, conic=-1.0, thickness=19.0,
                         glass_name="N-BK7", is_stop=True),
            make_surface(2, thickness=187.49632606588858),
            make_surface(3),
        ]
    )
    m = _system_matrix(element_matrices(system, 0.532, FakeGlass({"N-BK7": N_BK7_532}), "y"))
    assert -1.0 / m[1, 0] == pytest.approx(200.0, rel=1e-3)
    assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)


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
    np.testing.assert_allclose(m, [[1.0, 10.0 / 1.5 + 5.0], [0.0, 1.0]], atol=1e-12)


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


def test_paraxial_uses_lazy_abcd(monkeypatch):
    calls = []

    def fake_abcd(surface):
        calls.append(surface.index)
        return np.array([[1.0, 0.0], [-1.0 / 100.0, 1.0]])

    module = types.ModuleType("optray.optics.paraxial_element")
    module.abcd = fake_abcd
    monkeypatch.setitem(sys.modules, "optray.optics.paraxial_element", module)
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
    assert m[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert -1.0 / m[1, 0] == pytest.approx(100.0)


def test_infinite_inner_gap_rejected():
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=math.inf),
            make_surface(2),
        ]
    )
    with pytest.raises(ValueError):
        element_matrices(system, 0.55, FakeGlass({}), "y")
