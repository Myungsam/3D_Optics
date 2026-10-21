"""Shared transverse-basis transport (geometry/basis.py; lead mirror rule) and its three users:
``paraxial/parabasal.tangent_bases``, the a1 thin operator and the a2 inverse-aimed operator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.wave_types import Field, pilot_from_waist
from optray.geometry.basis import initial_basis, min_rotation, transport_basis
from optray.paraxial.parabasal import tangent_bases
from optray.trace.tracer import trace
from optray.wave.surface_op import inverse_aim, thin

BASIS_TOL = 1e-12  # orthonormality, handedness and the three-user comparison: round-off only
WL_UM = 0.55
N_GLASS = 1.5
N_RAYS = 8  # a2 ray grid of the three-user test (the field is tiny; only the frame is compared)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _assert_right_handed(basis, d):
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(basis @ d, 0.0, rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(np.cross(basis[0], basis[1]), d, rtol=0, atol=BASIS_TOL)


def _basis_about(d) -> np.ndarray:
    ex = _unit(np.cross([0.3, 1.0, 0.2], d))
    return np.stack([ex, np.cross(d, ex)])


def test_unchanged_direction_keeps_the_basis():
    d = _unit([0.1, -0.2, 1.0])
    basis = _basis_about(d)
    np.testing.assert_allclose(transport_basis(basis, d, d, False), basis, rtol=0, atol=BASIS_TOL)


def test_refraction_is_the_minimal_rotation():
    """d → d2 by the rotation about d × d2: the axis component of e_x is unchanged, the frame is
    right-handed and ``min_rotation`` maps d itself onto d2."""
    d, d2 = _unit([0.2, 0.1, 1.0]), _unit([-0.1, 0.3, 1.0])
    basis = _basis_about(d)
    out = transport_basis(basis, d, d2, False)
    _assert_right_handed(out, d2)
    axis = _unit(np.cross(d, d2))
    assert out[0] @ axis == pytest.approx(basis[0] @ axis, abs=BASIS_TOL)
    np.testing.assert_allclose(min_rotation(d[None, :], d, d2)[0], d2, rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(min_rotation(basis, d, d2), out, rtol=0, atol=BASIS_TOL)


def test_flat_fold_mirror_keeps_x_and_negates_y():
    """45° fold about x: x′ = reflect(x) = x, z′ = reflected chief, y′ = z′ × x′ = −reflect(y)."""
    d = np.array([0.0, 0.0, 1.0])
    normal = _unit([0.0, 1.0, -1.0])
    d2 = d - 2.0 * (d @ normal) * normal
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out = transport_basis(basis, d, d2, True)
    _assert_right_handed(out, d2)
    reflected_y = basis[1] - 2.0 * (basis[1] @ normal) * normal
    np.testing.assert_allclose(out[0], basis[0], rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(out[1], -reflected_y, rtol=0, atol=BASIS_TOL)


def test_oblique_mirror_reflects_x():
    d = _unit([0.1, 0.2, 1.0])
    normal = _unit([0.3, -0.4, -1.0])
    d2 = d - 2.0 * (d @ normal) * normal
    basis = _basis_about(d)
    out = transport_basis(basis, d, d2, True)
    _assert_right_handed(out, d2)
    np.testing.assert_allclose(out[0], basis[0] - 2.0 * (basis[0] @ normal) * normal, rtol=0, atol=BASIS_TOL)


@pytest.mark.parametrize("d", [(0.0, 0.0, 1.0), (0.2, -0.1, 1.0), (1e-7, 0.0, -1.0), (0.0, 0.0, -1.0)])
def test_initial_basis_is_right_handed_including_near_minus_z(d):
    """Start basis: global axes on axis, the minimal rotation otherwise, Gram–Schmidt near −z and the
    half turn about x on −z (fix-i3-paraxial behaviour, now shared)."""
    d = _unit(d)
    b = initial_basis(d)
    _assert_right_handed(b, d)
    if d[2] == 1.0:
        np.testing.assert_allclose(b, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], rtol=0, atol=BASIS_TOL)
    if d[2] == -1.0:
        np.testing.assert_allclose(b, [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], rtol=0, atol=BASIS_TOL)


def test_degenerate_directions_raise():
    d = np.array([0.0, 0.0, 1.0])
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="grazing"):
        transport_basis(basis, d, d, True)
    with pytest.raises(ValueError, match="reversal"):
        transport_basis(basis, d, -d, False)


# --- the three users give identical bases ------------------------------------------------------------


class _Glass:
    def __init__(self, media):
        self.media = media

    def indices(self, system, wl_um):
        return self.media[: len(system.surfaces)]


def _frame(rows, z, origin) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = rows[0], rows[1], z, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _field(frame, n) -> tuple[Field, object]:
    c = (np.arange(16) - 8) * 0.02
    x, y = np.meshgrid(c, c)
    u = np.exp(-(x * x + y * y) / 0.01).astype(np.complex64)
    f = Field(
        u=u, dx=0.02, dy=0.02, wl0_um=WL_UM, n=n, s_mm=0.0, representation="plane", ref_Q=None, ref_R=None, frame=frame
    )
    return f, pilot_from_waist((0.1, 0.1), (0.0, 0.0), 0.0, n, WL_UM, frame)


@pytest.fixture(scope="module")
def folded():
    """Oblique 3-D chief through a lens (S1, S2), a 30° COORDBRK (S3) and a tilted concave mirror (S4)."""
    cb = zt.make_surface(3, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, 30.0), (4, 0.0), (5, 0.0), (6, 0.0)))
    system = zt.build_system(
        [
            zt.make_surface(0, thickness=math.inf),
            zt.make_surface(1, thickness=5.0, curv=0.02, glass_name="G"),
            zt.make_surface(2, thickness=10.0, curv=-0.01),
            cb,
            zt.make_surface(4, thickness=-20.0, curv=-1.0 / 500.0, is_mirror=True),
            zt.make_surface(5),
        ]
    )
    glass = _Glass((1.0, N_GLASS, 1.0, 1.0, 1.0, 1.0))
    d0 = _unit([0.04, -0.06, 1.0])
    start = np.array([1.0, 1.5, 0.0]) - 5.0 * d0
    chief = trace(
        system, RayBundle(pos=start[None, :], dir=d0[None, :], wl_um=WL_UM, surface_index=1), glass, start_surface=1
    )
    assert chief.valid[0]
    return system, glass, chief, tangent_bases(system, chief)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_a1_matches_parabasal(folded, k):
    system, glass, chief, bases = folded
    b_in, b_out = bases[k - 1]
    frame = _frame(b_in, chief.dir[k - 1, 0], chief.pos[k, 0])
    field, pilot = _field(frame, glass.media[k - 1])
    out = np.asarray(thin.build_operator(system, glass, chief, k, WL_UM)(field, pilot).field.frame.matrix)
    np.testing.assert_allclose(out[:3, :2].T, b_out, rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(out[:3, 2], chief.dir[k, 0], rtol=0, atol=BASIS_TOL)


@pytest.mark.parametrize(("first", "end"), [(1, 1), (2, 2), (4, 4), (1, 4)])
def test_a2_matches_parabasal(folded, first, end):
    """Single surfaces and element mode S1..S4 (refraction, COORDBRK and the mirror chained)."""
    system, glass, chief, bases = folded
    b_in, _ = bases[first - 1]
    _, b_out = bases[end - 1]
    frame = _frame(b_in, chief.dir[first - 1, 0], chief.pos[first, 0])
    field, pilot = _field(frame, glass.media[first - 1])
    op = inverse_aim.build_operator(system, glass, chief, first, WL_UM, end_surface_index=end, n_rays=N_RAYS)
    out = np.asarray(op(field, pilot).field.frame.matrix)
    np.testing.assert_allclose(out[:3, :2].T, b_out, rtol=0, atol=BASIS_TOL)
    np.testing.assert_allclose(out[:3, 2], chief.dir[end, 0], rtol=0, atol=BASIS_TOL)
