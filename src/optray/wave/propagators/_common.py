"""Input invariants and result bookkeeping shared by the five propagators (contract v1.2/v1.3).

- :func:`check_inputs`: the ``Propagator`` input invariants (``pilot.s_mm == field.s_mm``,
  ``field.n`` and ``pilot.n`` equal to ``medium.n`` within ``INDEX_MATCH_TOL``,
  ``pilot.wl0_um == field.wl0_um``, finite ``ds``); a violation raises ``ValueError``.
- :func:`make_result`: sets the typed ``PropResult.pop_case`` (and its float index in
  ``diagnostics["pop_case"]``) from :func:`optray.wave.pilot.pop_case`, warns ``energy_loss`` when
  ``|energy_ratio − 1| > ENERGY_LOSS_WARN_REL`` and ``pop_case_mismatch`` when the producer covers
  only some POP cases (ASM: ``in_in``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import get_args

from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    INDEX_MATCH_TOL,
    DiagnosticKey,
    Field,
    Medium,
    PilotState,
    PopCase,
    PropResult,
    WaveWarning,
)
from optray.wave.pilot import pop_case

PLANE_MATCH_TOL_MM = 1e-9  # field and pilot must sit on the same plane
WL_MATCH_TOL_REL = 1e-12  # field and pilot must carry the same vacuum wavelength


def check_inputs(field: Field, pilot: PilotState, ds: float, medium: Medium) -> None:
    """Raise ``ValueError`` unless the inputs satisfy the ``Propagator`` invariants."""
    if abs(field.n - medium.n) > INDEX_MATCH_TOL:
        raise ValueError(f"field index {field.n} does not match medium index {medium.n}")
    if abs(pilot.n - medium.n) > INDEX_MATCH_TOL:
        raise ValueError(f"pilot index {pilot.n} does not match medium index {medium.n}")
    if abs(pilot.s_mm - field.s_mm) > PLANE_MATCH_TOL_MM:
        raise ValueError(f"pilot plane s = {pilot.s_mm} mm differs from field plane s = {field.s_mm} mm")
    if abs(pilot.wl0_um - field.wl0_um) > WL_MATCH_TOL_REL * field.wl0_um:
        raise ValueError(f"pilot wavelength {pilot.wl0_um} µm differs from field wavelength {field.wl0_um} µm")
    if not math.isfinite(ds):
        raise ValueError(f"ds must be finite, got {ds!r}")


def make_result(
    field: Field,
    pilot_out: PilotState,
    pilot_in: PilotState,
    ds: float,
    diagnostics: Mapping[DiagnosticKey, float],
    warnings: tuple[WaveWarning, ...] | list[WaveWarning] = (),
    *,
    extras: Mapping[str, Field] | None = None,
    covers: tuple[PopCase, ...] | None = None,
) -> PropResult:
    """``PropResult`` with ``pop_case`` of the segment ``[pilot_in.s_mm, + ds]`` and the shared warnings.

    ``covers`` lists the POP cases the producer is valid for; ``None`` means any case.
    """
    case = pop_case(pilot_in, ds)
    diag: dict[DiagnosticKey, float] = dict(diagnostics)
    diag["pop_case"] = float(get_args(PopCase).index(case))
    warns = list(warnings)
    if covers is not None and case not in covers:
        warns.append(("pop_case_mismatch", f"POP 경우 불일치: {case} 구간 (이 전파기는 {', '.join(covers)} 전용)"))
    ratio = diag.get("energy_ratio")
    if ratio is not None and abs(ratio - 1.0) > ENERGY_LOSS_WARN_REL:
        warns.append(("energy_loss", f"에너지 보존 위반: P_out/P_in = {ratio:.4f} (허용 ±{ENERGY_LOSS_WARN_REL:g})"))
    return PropResult(
        field, pilot_out, extras=dict(extras or {}), diagnostics=diag, warnings=tuple(warns), pop_case=case
    )
