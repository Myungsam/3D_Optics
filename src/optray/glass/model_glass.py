"""Conrady two-term model glass from (nd, vd) (F-glass-6)."""

from __future__ import annotations

from optray.contracts.glass_types import (
    MODEL_GLASS_CATALOG,
    MODEL_GLASS_WL_RANGE_UM,
    GlassRecord,
)

# ac04 line wavelengths (Schott d, F, C), um
LAMBDA_D_UM = 0.5875618
LAMBDA_F_UM = 0.4861327
LAMBDA_C_UM = 0.6562725


def model_glass(nd: float, vd: float) -> GlassRecord:
    """n(λ) = n0 + A/λ with A = ((nd-1)/vd)/(1/λF - 1/λC), n0 = nd - A/λd, B = 0."""
    a = ((nd - 1.0) / vd) / (1.0 / LAMBDA_F_UM - 1.0 / LAMBDA_C_UM)
    n0 = nd - a / LAMBDA_D_UM
    return GlassRecord(
        name=f"MODEL_{nd:g}_{vd:g}",
        catalog=MODEL_GLASS_CATALOG,
        db_path="",
        formula="conrady",
        coefficients=(n0, a, 0.0),
        wl_range_um=MODEL_GLASS_WL_RANGE_UM,
    )
