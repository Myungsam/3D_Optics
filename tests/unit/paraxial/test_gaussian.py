"""Scalar axial Gaussian q propagation (M3a; AC-8 paraxial w0, AC-11 reference)."""
from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import pilot_from_waist
from optray.paraxial.gaussian import (
    beam_radius,
    curvature_radius,
    free_space,
    propagate_q,
    q_from_waist,
    thin_lens,
    waist,
)

AC08 = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text("utf8"))[
    "ac08"
]
WL = AC08["paraxial"]["lambda_um"]
TOL = AC08["tol_rel"]

FLOAT_REL = 1e-12
"""Relative round-off of a few complex float64 Möbius steps."""
Q_CANCEL_REL = 1e-9
"""Waist distance −Re Q after f³/(f² + zR²) cancellation: a few 1e-12 of zR²/f² ~ 1e3."""
FAR_FIELD_APPROX_REL = 1e-3
"""λf/(πw) drops the factor 1/√(1 + (f/zR)²): (f/zR)²/2 ≈ 2e-4 for the AC-8 cases."""
M2_FAR_FIELD_APPROX_REL = 5e-3
"""Same approximation for the embedded beam w/M (zR/M² ≈ 1.7 m, f = 100 mm): ≈ 1.8e-3."""
FAR_FIELD_Z_REL = 1e-6
"""w(z)/z vs θ at z = 1e7 mm: (zR/z)²/2 with zR ≈ 0.4 m, far below 1e-6."""


def _focus(w_mm: float, f_mm: float, m2: float = 1.0) -> tuple[float, float]:
    q = q_from_waist(w_mm, WL, m2=m2)  # waist at the lens
    q = propagate_q(q, [thin_lens(f_mm), free_space(f_mm)])
    return waist(q, WL, m2=m2)


@pytest.mark.parametrize(
    ("f", "w"), list(zip(AC08["paraxial"]["cases_f_mm"], AC08["paraxial"]["cases_w_mm"], strict=True))
)
def test_thin_lens_waist_matches_analytic(f: float, w: float) -> None:
    dist, w0 = _focus(w, f)
    zr = math.pi * w**2 / (WL * 1e-3)
    assert w0 == pytest.approx(w / math.sqrt(1 + (zr / f) ** 2), rel=FLOAT_REL)  # exact
    assert w0 == pytest.approx(WL * 1e-3 * f / (math.pi * w), rel=FAR_FIELD_APPROX_REL)  # λf/(πw)
    # waist sits just short of +f (behind the plane at +f): converging lens focuses at +f
    assert dist == pytest.approx(-(f**3) / (f**2 + zr**2), rel=Q_CANCEL_REL)


def test_ac08_reference_value() -> None:
    _, w0 = _focus(1.0, 100.0)
    assert w0 * 1e3 == pytest.approx(AC08["paraxial"]["w0_um"], rel=TOL)


def test_sign_converging_lens_focus_is_ahead() -> None:
    q = propagate_q(q_from_waist(1.0, WL), thin_lens(100.0))
    dist, _ = waist(q, WL)
    assert 99.0 < dist < 100.0  # waist ahead of the lens, near +f
    assert q.imag > 0 and curvature_radius(q) < 0  # converging: R < 0 in Siegman convention


def test_free_space_matches_analytic() -> None:
    w0, wl_mm = 0.5, WL * 1e-3
    zr = math.pi * w0**2 / wl_mm
    for z in (-300.0, 0.0, 120.0, 1000.0):
        q = propagate_q(q_from_waist(w0, WL), free_space(z))
        assert beam_radius(q, WL) == pytest.approx(w0 * math.sqrt(1 + (z / zr) ** 2), rel=FLOAT_REL)
        if z:
            assert curvature_radius(q) == pytest.approx(z * (1 + (zr / z) ** 2), rel=FLOAT_REL)
    assert math.isinf(curvature_radius(q_from_waist(w0, WL)))


def test_q_from_waist_offset_roundtrip() -> None:
    q = q_from_waist(0.3, WL, z_mm=40.0)
    dist, w0 = waist(q, WL)
    assert dist == pytest.approx(-40.0)
    assert w0 == pytest.approx(0.3)


def test_glass_slab_reduced_distance() -> None:
    n, d, w0 = 1.5, 30.0, 0.4
    q0 = q_from_waist(w0, WL)
    q1 = propagate_q(q0, free_space(d, n))
    assert q1 == pytest.approx(q0 + d / n)
    # in-glass beam obeys zR = π·n·w0²/λ: w(d) = w0·sqrt(1 + (d/zR)²)
    zr = math.pi * n * w0**2 / (WL * 1e-3)
    assert beam_radius(q1, WL) == pytest.approx(w0 * math.sqrt(1 + (d / zr) ** 2), rel=FLOAT_REL)
    # index only enters via d/n: equals vacuum propagation over d/n for the reduced Q
    assert q1 == pytest.approx(propagate_q(q0, free_space(d / n)))


def test_flat_interface_keeps_waist_size_and_scales_zr() -> None:
    # flat refraction vacuum -> n: reduced matrix is identity, so Q (and w) is unchanged
    q = q_from_waist(0.4, WL, z_mm=25.0)
    assert propagate_q(q, np.eye(2)) == q
    dist_v, w0_v = waist(q, WL, n=1.0)
    dist_g, w0_g = waist(q, WL, n=1.5)
    assert w0_v == pytest.approx(w0_g)
    assert dist_g == pytest.approx(1.5 * dist_v)


def test_m2_scaling() -> None:
    m2, w0, wl_mm = 3.0, 0.5, WL * 1e-3
    zr = math.pi * w0**2 / (m2 * wl_mm)
    for z in (0.0, 200.0, 800.0):
        q = propagate_q(q_from_waist(w0, WL, m2=m2), free_space(z))
        assert beam_radius(q, WL, m2=m2) == pytest.approx(w0 * math.sqrt(1 + (z / zr) ** 2), rel=FLOAT_REL)
    # focused waist scales with M²: w0' = M²·λf/(π w)
    _, w0f = _focus(1.0, 100.0, m2=m2)
    zr_emb = math.pi * (1.0 / m2**0.5) ** 2 / (WL * 1e-3)  # embedded Gaussian: w/M
    assert w0f == pytest.approx(m2**0.5 * (1.0 / m2**0.5) / math.sqrt(1 + (zr_emb / 100.0) ** 2), rel=FLOAT_REL)
    assert w0f == pytest.approx(m2 * WL * 1e-3 * 100.0 / math.pi, rel=M2_FAR_FIELD_APPROX_REL)  # M²λf/(πw)
    # divergence-waist product grows by M²: far-field half-angle θ = M²λ/(π w0)
    qf = propagate_q(q_from_waist(w0, WL, m2=m2), free_space(1e7))
    assert beam_radius(qf, WL, m2=m2) / 1e7 == pytest.approx(m2 * wl_mm / (math.pi * w0), rel=FAR_FIELD_Z_REL)


def test_consistent_with_pilot_state() -> None:
    w0, n = 0.3, 1.5
    p = pilot_from_waist((w0, w0), (10.0, 10.0), 55.0, n, WL, IDENTITY_FRAME)
    q_phys = p.n * p.Q[0, 0]
    assert p.Q[0, 0] == pytest.approx(q_from_waist(w0, WL, n=n, z_mm=45.0))
    assert q_phys.real == pytest.approx(45.0)
    assert waist(p.Q[0, 0], WL, n=n) == pytest.approx((-45.0, w0))


def test_propagate_q_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        propagate_q(1j, [np.eye(3)])
    with pytest.raises(ValueError):
        beam_radius(-1j, WL)
    with pytest.raises(ValueError):
        q_from_waist(1.0, WL, m2=0.5)
    with pytest.raises(ValueError):
        waist(1.0 - 1j, WL)


def test_thin_lens_zero_focal_length_raises_value_error() -> None:
    with pytest.raises(ValueError):
        thin_lens(0.0)


def test_propagate_q_singular_denominator_raises_value_error() -> None:
    """C·Q + D = 0 (Q = −D/C) has no image; report it as ValueError, not ZeroDivisionError."""
    with pytest.raises(ValueError):
        propagate_q(2.0 + 0j, np.array([[1.0, 0.0], [-0.5, 1.0]]))
