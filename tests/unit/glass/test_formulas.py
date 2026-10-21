import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.glass_types import (
    GLASS_RANGE_MESSAGE,
    GlassRangeError,
    GlassRecord,
)
from optray.glass.formulas import refractive_index
from optray.glass.model_glass import LAMBDA_C_UM, LAMBDA_D_UM, LAMBDA_F_UM, model_glass

DATA = Path(__file__).parents[2] / "data"
AC = tomllib.loads((DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac04"]
TOL = AC["tol_abs_index"]
# Reference formulas are re-evaluated in float64 with the same operation order, so only round-off remains.
ROUNDOFF = 1e-12
LAMBDA_D, LAMBDA_F, LAMBDA_C = AC["lambda_d_um"], AC["lambda_F_um"], AC["lambda_C_um"]
FIXTURE = {
    e["record"]["name"]: e
    for e in json.loads((DATA / "glass_fixture.json").read_text(encoding="utf-8"))
}


def load(name: str) -> GlassRecord:
    d = FIXTURE[name]["record"]
    return GlassRecord(
        **{
            **d,
            "coefficients": tuple(d["coefficients"]),
            "wl_range_um": tuple(d["wl_range_um"]),
            "tabulated": tuple(tuple(r) for r in d["tabulated"]),
        }
    )


def rec(formula: str, coeffs: tuple[float, ...], wl_range=(0.3, 1.0)) -> GlassRecord:
    return GlassRecord("t", "TEST", "x", formula, coeffs, wl_range)  # type: ignore[arg-type]


def named(formula: str, coeffs: tuple[float, ...]) -> GlassRecord:
    return GlassRecord("POLEGLASS", "TEST", "x", formula, coeffs, (0.3, 1.0))  # type: ignore[arg-type]


def test_model_glass_wavelengths_match_ac04():
    assert (LAMBDA_D_UM, LAMBDA_F_UM, LAMBDA_C_UM) == (LAMBDA_D, LAMBDA_F, LAMBDA_C)


def test_fixture_provenance():
    for e in FIXTURE.values():
        assert e["provenance"]["db_commit"] == AC["db_commit"]
        assert e["provenance"]["db_path"].startswith("database/data/")


def test_n_bk7_catalog():
    r = load("N-BK7")
    cat = AC["catalog_values"]
    for wl, key in (
        (LAMBDA_D, "N-BK7_nd"),
        (LAMBDA_F, "N-BK7_nF"),
        (LAMBDA_C, "N-BK7_nC"),
    ):
        assert abs(refractive_index(r, wl) - cat[key]) <= TOL


def test_reference_lens_glasses():
    cat = AC["catalog_values"]
    for name in ("N-BAF10", "N-SF10"):
        assert abs(refractive_index(load(name), LAMBDA_D) - cat[f"{name}_nd"]) <= TOL


def test_n_bk7_out_of_range_message():
    r = load("N-BK7")
    with pytest.raises(GlassRangeError) as exc:
        refractive_index(r, 3.0)
    assert str(exc.value) == GLASS_RANGE_MESSAGE.format(
        name="N-BK7", wl_min=0.3, wl_max=2.5, wl=3.0
    )
    assert exc.value.wl_um == 3.0
    with pytest.raises(GlassRangeError):
        refractive_index(r, np.array([0.5, 0.2]))
    with pytest.raises(GlassRangeError):
        refractive_index(r, float("nan"))


def test_range_endpoints_inclusive():
    r = load("N-BK7")
    refractive_index(r, 0.3)
    refractive_index(r, 2.5)


def test_sio2_malitson_own_formula():
    r = load("SiO2")
    assert r.formula == "formula 1"
    wl = np.array([LAMBDA_D, 1.0, 3.0])
    l2 = wl**2
    ref = np.sqrt(
        1
        + 0.6961663 * l2 / (l2 - 0.0684043**2)
        + 0.4079426 * l2 / (l2 - 0.1162414**2)
        + 0.8974794 * l2 / (l2 - 9.896161**2)
    )
    np.testing.assert_allclose(refractive_index(r, wl), ref, atol=ROUNDOFF)


def test_caf2_malitson_own_formula():
    r = load("CaF2")
    assert r.formula == "formula 1"
    wl = np.array([LAMBDA_D, 1.0, 5.0])
    l2 = wl**2
    ref = np.sqrt(
        1
        + 0.5675888 * l2 / (l2 - 0.050263605**2)
        + 0.4710914 * l2 / (l2 - 0.1003909**2)
        + 3.8484723 * l2 / (l2 - 34.649040**2)
    )
    np.testing.assert_allclose(refractive_index(r, wl), ref, atol=ROUNDOFF)


def test_cdgm_formula2_own_formula():
    r = load("H-K9L")
    assert r.formula == "formula 2"
    wl = np.array([LAMBDA_D, 0.8, 2.0])
    l2 = wl**2
    ref = np.sqrt(
        1
        + 0.614555251 * l2 / (l2 - 0.0145987884)
        + 0.656775017 * l2 / (l2 - 0.00287769588)
        + 1.02699346 * l2 / (l2 - 107.653051)
    )
    np.testing.assert_allclose(refractive_index(r, wl), ref, atol=ROUNDOFF)


def test_tabulated_n():
    r = load("Al2O3-Boidin")
    assert r.formula == "tabulated n"
    assert refractive_index(r, 0.50) == pytest.approx(1.68691)
    assert refractive_index(r, 0.51) == pytest.approx((1.68691 + 1.68496) / 2)
    with pytest.raises(GlassRangeError):
        refractive_index(r, 0.1)


def test_formula_4_hulme():
    r = load("Ag3AsS3-e")
    c = r.coefficients
    wl = 1.0
    ref = np.sqrt(c[0] + c[1] / (wl**2 - c[3]) + c[9] * wl ** c[10])
    assert refractive_index(r, wl) == pytest.approx(ref, abs=ROUNDOFF)


def test_formula_6_gas():
    r = rec(
        "formula 6",
        (0, 2.50141e-3, 91.012, 5.00283e-4, 87.892, 5.22343e-2, 214.02),
        (0.14, 0.57),
    )
    wl = 0.5
    ref = (
        1
        + 2.50141e-3 / (91.012 - wl**-2)
        + 5.00283e-4 / (87.892 - wl**-2)
        + 5.22343e-2 / (214.02 - wl**-2)
    )
    assert refractive_index(r, wl) == pytest.approx(ref, abs=ROUNDOFF)


def test_formula_7_8_9_hand_values():
    wl = 0.6
    u = 1 / (wl**2 - 0.028)
    c7 = (1.5, 0.01, 0.002, -0.003, 0.0004, -0.00005)
    ref7 = (
        c7[0] + c7[1] * u + c7[2] * u**2 + c7[3] * wl**2 + c7[4] * wl**4 + c7[5] * wl**6
    )
    assert refractive_index(rec("formula 7", c7), wl) == pytest.approx(ref7, abs=ROUNDOFF)

    n = refractive_index(
        rec("formula 8", (0.452505, 0.09939, 0.070537, -0.000150), (0.495, 0.67)), wl
    )
    lhs = 0.452505 + 0.09939 * wl**2 / (wl**2 - 0.070537) - 0.000150 * wl**2
    assert (n**2 - 1) / (n**2 + 2) == pytest.approx(lhs, abs=ROUNDOFF)

    c9 = (2.3, 0.1, 0.05, 0.02, 0.4, 0.01)
    n = refractive_index(rec("formula 9", c9), wl)
    ref9 = (
        c9[0]
        + c9[1] / (wl**2 - c9[2])
        + c9[3] * (wl - c9[4]) / ((wl - c9[4]) ** 2 + c9[5])
    )
    assert n**2 == pytest.approx(ref9, abs=ROUNDOFF)


def test_formula_3_5_polynomial():
    assert refractive_index(
        rec("formula 3", (2.0, 0.1, 2.0, -0.01, -2.0)), 0.5
    ) ** 2 == pytest.approx(2 + 0.1 * 0.25 - 0.01 / 0.25)
    assert refractive_index(rec("formula 5", (1.5, 0.004, -2.0)), 0.5) == pytest.approx(
        1.5 + 0.004 / 0.25
    )


def test_conrady_model_glass():
    r = model_glass(1.5168, 64.17)
    assert r.formula == "conrady" and r.catalog == "MODEL"
    assert r.coefficients[2] == 0.0 and r.wl_range_um == (0.3, 2.5)
    assert refractive_index(r, LAMBDA_D) == pytest.approx(1.5168, abs=ROUNDOFF)
    nf, nc = refractive_index(r, np.array([LAMBDA_F, LAMBDA_C]))
    assert (1.5168 - 1) / (nf - nc) == pytest.approx(64.17, rel=ROUNDOFF)
    with pytest.raises(GlassRangeError):
        refractive_index(r, 3.0)


def test_non_finite_index_raises_with_glass_name():
    pole = named("formula 1", (0.0, 1.0, 0.5))  # (n^2 - 1) has a pole at wl = 0.5 um
    with pytest.raises(ValueError, match="POLEGLASS"):
        refractive_index(pole, 0.5)
    negative = named("formula 1", (-5.0, 0.0, 0.5))  # n^2 < 0
    with pytest.raises(ValueError, match="POLEGLASS"):
        refractive_index(negative, np.array([0.4, 0.5]))


def test_unsupported_formula_raises():
    with pytest.raises(ValueError):
        refractive_index(rec("formula 99", (1.0,)), 0.5)


def test_scalar_and_vector_shapes():
    r = load("N-BK7")
    assert isinstance(refractive_index(r, 0.5), float)
    assert refractive_index(r, np.linspace(0.4, 0.7, 7)).shape == (7,)
