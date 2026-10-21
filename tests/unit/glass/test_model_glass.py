"""model_glass checked directly against an independent Conrady (n0 + A/wl) computation."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.glass_types import MODEL_GLASS_CATALOG, MODEL_GLASS_WL_RANGE_UM
from optray.glass.formulas import refractive_index
from optray.glass.model_glass import model_glass

AC = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))["ac04"]
WL_D, WL_F, WL_C = AC["lambda_d_um"], AC["lambda_F_um"], AC["lambda_C_um"]
# Closed form vs 2x2 linear solve: both float64, differing only by round-off.
ROUNDOFF = 1e-12
CASES = [(1.5168, 64.17), (1.6727, 32.21), (1.4585, 67.82), (2.0, 20.0)]


def conrady_by_linear_solve(nd: float, vd: float) -> tuple[float, float]:
    """Solve n(wl_d) = nd and n(wl_F) - n(wl_C) = (nd - 1)/vd for (n0, A) in n = n0 + A/wl."""
    mat = np.array([[1.0, 1.0 / WL_D], [0.0, 1.0 / WL_F - 1.0 / WL_C]])
    rhs = np.array([nd, (nd - 1.0) / vd])
    n0, a = np.linalg.solve(mat, rhs)
    return float(n0), float(a)


@pytest.mark.parametrize(("nd", "vd"), CASES)
def test_coefficients_match_linear_solve(nd, vd):
    n0, a = conrady_by_linear_solve(nd, vd)
    r = model_glass(nd, vd)
    assert r.formula == "conrady"
    assert r.coefficients == (pytest.approx(n0, abs=ROUNDOFF), pytest.approx(a, abs=ROUNDOFF), 0.0)


@pytest.mark.parametrize(("nd", "vd"), CASES)
def test_index_curve_matches_independent_evaluation(nd, vd):
    n0, a = conrady_by_linear_solve(nd, vd)
    wl = np.linspace(*MODEL_GLASS_WL_RANGE_UM, 25)
    np.testing.assert_allclose(refractive_index(model_glass(nd, vd), wl), n0 + a / wl, atol=ROUNDOFF)


@pytest.mark.parametrize(("nd", "vd"), CASES)
def test_reproduces_nd_and_abbe_number(nd, vd):
    r = model_glass(nd, vd)
    n_d, n_f, n_c = (refractive_index(r, w) for w in (WL_D, WL_F, WL_C))
    assert n_d == pytest.approx(nd, abs=ROUNDOFF)
    assert (n_d - 1.0) / (n_f - n_c) == pytest.approx(vd, rel=ROUNDOFF)


def test_normal_dispersion_and_metadata():
    r = model_glass(1.5168, 64.17)
    assert r.catalog == MODEL_GLASS_CATALOG
    assert r.wl_range_um == MODEL_GLASS_WL_RANGE_UM
    assert r.db_path == ""
    assert not r.birefringent
    assert r.name == "MODEL_1.5168_64.17"
    n = refractive_index(r, np.linspace(*MODEL_GLASS_WL_RANGE_UM, 10))
    assert np.all(np.diff(n) < 0)  # index falls with wavelength
