import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from optray.contracts.glass_types import (
    GLASS_RANGE_MESSAGE,
    GlassRangeError,
    GlassRecord,
)
from optray.glass.formulas import refractive_index

DB = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "optray/glassdb-raw/c5c2f188/database/data"
)
AC = tomllib.loads(
    (Path(__file__).parents[2] / "data/ac_constants.toml").read_text(encoding="utf-8")
)["ac04"]
TOL = AC["tol_abs_index"]
LAMBDA_D, LAMBDA_F, LAMBDA_C = AC["lambda_d_um"], 0.4861327, 0.6562725

pytestmark = pytest.mark.skipif(not DB.is_dir(), reason="glass DB cache missing")


def load(rel: str, name: str, ftype: str | None = None) -> GlassRecord:
    doc = yaml.safe_load((DB / rel).read_text(encoding="utf-8"))
    entry = next(e for e in doc["DATA"] if ftype is None or e["type"] == ftype)
    if entry["type"].startswith("formula"):
        lo, hi = map(float, str(entry["wavelength_range"]).split())
        coeffs = tuple(float(x) for x in str(entry["coefficients"]).split())
        return GlassRecord(name, rel, entry["type"], coeffs, (lo, hi))
    rows = [
        tuple(float(x) for x in line.split()[:2])
        for line in entry["data"].strip().splitlines()
    ]
    return GlassRecord(
        name, rel, entry["type"], (), (rows[0][0], rows[-1][0]), tabulated=tuple(rows)
    )


def test_n_bk7_catalog():
    rec = load("specs/schott/optical/N-BK7.yml", "N-BK7")
    for wl, ref in ((LAMBDA_D, 1.51680), (LAMBDA_F, 1.52238), (LAMBDA_C, 1.51432)):
        assert abs(refractive_index(rec, wl) - ref) <= TOL


def test_n_bk7_out_of_range_message():
    rec = load("specs/schott/optical/N-BK7.yml", "N-BK7")
    with pytest.raises(GlassRangeError) as exc:
        refractive_index(rec, 3.0)
    assert str(exc.value) == GLASS_RANGE_MESSAGE.format(
        name="N-BK7", wl_min=0.3, wl_max=2.5, wl=3.0
    )
    with pytest.raises(GlassRangeError):
        refractive_index(rec, np.array([0.5, 0.2]))


def test_sio2_malitson_independent():
    rec = load("main/SiO2/nk/Malitson.yml", "SiO2")
    wl = np.array([0.5875618, 1.0, 3.0])
    l2 = wl**2
    ref = np.sqrt(
        1
        + 0.6961663 * l2 / (l2 - 0.0684043**2)
        + 0.4079426 * l2 / (l2 - 0.1162414**2)
        + 0.8974794 * l2 / (l2 - 9.896161**2)
    )
    np.testing.assert_allclose(refractive_index(rec, wl), ref, atol=1e-12)
    assert abs(refractive_index(rec, LAMBDA_D) - 1.45846) < 1e-5  # Malitson 1965


def test_caf2_malitson():
    rec = load("main/CaF2/nk/Malitson.yml", "CaF2")
    assert abs(refractive_index(rec, LAMBDA_D) - 1.43385) < 1e-4


def test_cdgm_formula2():
    rec = load("specs/cdgm/optical/H-K9L.yml", "H-K9L")
    assert rec.formula == "formula 2"
    assert abs(refractive_index(rec, LAMBDA_D) - 1.516800) <= TOL  # yml nd field


def test_tabulated_n():
    rec = load("main/Al2O3/nk/Boidin.yml", "Al2O3", "tabulated n")
    assert refractive_index(rec, 0.50) == pytest.approx(1.68691)
    assert refractive_index(rec, 0.51) == pytest.approx((1.68691 + 1.68496) / 2)
    with pytest.raises(GlassRangeError):
        refractive_index(rec, 0.1)


def test_formula_4_hulme():
    rec = load("main/Ag3AsS3/nk/Hulme-e.yml", "Ag3AsS3-e")
    c = rec.coefficients
    wl = 1.0
    ref = np.sqrt(c[0] + c[1] / (wl**2 - c[3]) + c[9] * wl ** c[10])
    assert refractive_index(rec, wl) == pytest.approx(ref, abs=1e-12)


def test_formula_6_gas():
    rec = GlassRecord(
        "gas",
        "x",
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
    assert refractive_index(rec, wl) == pytest.approx(ref, abs=1e-12)


def test_formula_7_8_9_hand_values():
    wl = 0.6
    u = 1 / (wl**2 - 0.028)
    c7 = (1.5, 0.01, 0.002, -0.003, 0.0004, -0.00005)
    ref7 = (
        c7[0] + c7[1] * u + c7[2] * u**2 + c7[3] * wl**2 + c7[4] * wl**4 + c7[5] * wl**6
    )
    r7 = GlassRecord("h", "x", "formula 7", c7, (0.3, 1.0))
    assert refractive_index(r7, wl) == pytest.approx(ref7, abs=1e-12)

    r8 = GlassRecord(
        "r", "x", "formula 8", (0.452505, 0.09939, 0.070537, -0.000150), (0.495, 0.67)
    )
    lhs = 0.452505 + 0.09939 * wl**2 / (wl**2 - 0.070537) - 0.000150 * wl**2
    n = refractive_index(r8, wl)
    assert (n**2 - 1) / (n**2 + 2) == pytest.approx(lhs, abs=1e-12)

    c9 = (2.3, 0.1, 0.05, 0.02, 0.4, 0.01)
    r9 = GlassRecord("e", "x", "formula 9", c9, (0.3, 1.0))
    n = refractive_index(r9, wl)
    ref9 = (
        c9[0]
        + c9[1] / (wl**2 - c9[2])
        + c9[3] * (wl - c9[4]) / ((wl - c9[4]) ** 2 + c9[5])
    )
    assert n**2 == pytest.approx(ref9, abs=1e-12)


def test_formula_3_5_polynomial():
    r3 = GlassRecord("p", "x", "formula 3", (2.0, 0.1, 2.0, -0.01, -2.0), (0.3, 1.0))
    assert refractive_index(r3, 0.5) ** 2 == pytest.approx(2 + 0.1 * 0.25 - 0.01 / 0.25)
    r5 = GlassRecord("c", "x", "formula 5", (1.5, 0.004, -2.0), (0.3, 1.0))
    assert refractive_index(r5, 0.5) == pytest.approx(1.5 + 0.004 / 0.25)


def test_vectorized_shape():
    rec = load("specs/schott/optical/N-BK7.yml", "N-BK7")
    assert refractive_index(rec, np.linspace(0.4, 0.7, 7)).shape == (7,)
