"""a3 hybrid surface operator (plan §2.3(a) a3; ``ENTRYPOINTS["surface_op.hybrid"]``).

Chooses per surface between the fast a1 thin element and the a2 inverse-aimed ray map by measuring
them against each other on a probe: the field is resampled to ``A3_PROBE_GRID``² (same extent, real
amplitude, plane representation), both operators run on it, and the intensity-weighted RMS of the
piston-free total-phase difference is compared with ``A3_RMS_THRESHOLD_WAVES``. At or below it a1 is
used, above it a2. The probe depends on the beam, so the decision is taken at call time and cached per
(grid, beam size, frame); ``model`` reports the last decision (``"ray"`` before the first call).

a2 is used without a probe when a1 cannot stand in for it: element mode (a1 is single-surface), a
chief ray that fails in the factory (N3: a1 rejects a vignetted chief, a2 re-traces it without
apertures and accepts it), a chief a1 refuses for another reason, or a probe where a2 carries no power.

Debug attributes (``PropResult`` has no key for them): ``selection`` (``"thin"``, ``"ray"`` or
``None`` before the first call), ``selection_reason`` and ``probe_rms_waves`` (``None`` when no probe
ran) describe the last decision.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import TraceResult
from optray.contracts.wave_types import (
    A3_PROBE_GRID,
    A3_RMS_THRESHOLD_WAVES,
    Field,
    JacobianSeed,
    PilotState,
    PropResult,
    SurfaceOperator,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import LensSystem
from optray.wave.surface_op import inverse_aim, thin

__all__ = ["HybridOperator", "build_operator"]

BEAM_KEY_DIGITS = 3  # significant digits of the intensity second moment in the decision cache key

F64 = NDArray[np.float64]


def _total(field: Field) -> NDArray[np.complex128]:
    """Total field ``u·exp(i·φ_ref)`` on the field's plane grid (D10, D18)."""
    ny, nx = field.u.shape
    x = ((np.arange(nx) - nx // 2) * field.dx)[None, :] * np.ones((ny, 1))
    y = ((np.arange(ny) - ny // 2) * field.dy)[:, None] * np.ones((1, nx))
    ref = np.zeros_like(x)
    if field.representation == "sphere_exact":
        assert field.ref_R is not None
        ref = sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n)
    elif field.representation == "sphere_quad":
        assert field.ref_Q is not None
        q = np.linalg.inv(field.ref_Q).real
        ref = -0.5 * field.k0_per_mm * (q[0, 0] * x * x + (q[0, 1] + q[1, 0]) * x * y + q[1, 1] * y * y)
    return field.u.astype(np.complex128) * np.exp(1j * ref)


def _probe_field(field: Field) -> Field:
    """``field`` resampled to ``A3_PROBE_GRID``² over the same extent as a real-amplitude plane field."""
    ny, nx = field.u.shape
    n = A3_PROBE_GRID
    rows, cols = np.meshgrid(
        (np.arange(n) - n // 2) * (ny / n) + ny // 2, (np.arange(n) - n // 2) * (nx / n) + nx // 2, indexing="ij"
    )
    amp = map_coordinates(np.abs(field.u).astype(np.float64), [rows, cols], order=1, mode="constant")
    return replace(
        field,
        u=amp.astype(field.u.dtype),
        dx=field.dx * nx / n,
        dy=field.dy * ny / n,
        representation="plane",
        ref_Q=None,
        ref_R=None,
    )


def _rms_waves(a: Field, b: Field) -> float | None:
    """Weighted (by ``|b|²``) RMS of the piston-free total-phase difference of ``a`` and ``b`` in
    waves, ``None`` if ``b`` carries no power."""
    ta, tb = _total(a), _total(b)
    weight = np.abs(tb) ** 2
    if not weight.sum() > 0.0:
        return None
    w = weight / weight.sum()
    err = np.angle(ta * np.conj(tb))
    piston = np.angle(np.sum(w * np.exp(1j * err)))
    e = np.angle(np.exp(1j * (err - piston)))
    return float(np.sqrt(np.sum(w * e * e)) / (2.0 * math.pi))


class HybridOperator:
    """``SurfaceOperator`` that delegates to a1 or a2 (module docstring); built by :func:`build_operator`."""

    def __init__(
        self,
        ray: SurfaceOperator,
        thin_op: SurfaceOperator | None,
        probe_ray: SurfaceOperator | None,
        surface_index: int,
        reason: str,
    ) -> None:
        self.surface_index = surface_index
        self._ray, self._thin, self._probe_ray = ray, thin_op, probe_ray
        self._decisions: dict[tuple, tuple[str, float | None, str]] = {}
        self.selection: str | None = None
        self.selection_reason = reason
        self.probe_rms_waves: float | None = None

    @property
    def model(self) -> str:
        return "thin" if self.selection == "thin" else "ray"

    def _decide(self, field: Field, pilot: PilotState) -> tuple[str, float | None, str]:
        if self._thin is None or self._probe_ray is None:
            return "ray", None, self.selection_reason
        ny, nx = field.u.shape
        inten = np.abs(field.u).astype(np.float64) ** 2
        x = (np.arange(nx) - nx // 2) * field.dx
        y = (np.arange(ny) - ny // 2) * field.dy
        total = inten.sum()
        r2 = float((inten * (x[None, :] ** 2 + y[:, None] ** 2)).sum() / total) if total > 0.0 else 0.0
        key = (field.u.shape, field.dx, field.dy, field.n, field.frame.matrix, float(f"{r2:.{BEAM_KEY_DIGITS}g}"))
        if key not in self._decisions:
            probe = _probe_field(field)
            rms = _rms_waves(self._thin(probe, pilot).field, self._probe_ray(probe, pilot).field)
            if rms is None:
                self._decisions[key] = ("ray", None, "a2 probe carries no power")
            elif rms <= A3_RMS_THRESHOLD_WAVES:
                self._decisions[key] = ("thin", rms, "a1 within the probe threshold of a2")
            else:
                self._decisions[key] = ("ray", rms, "a1 differs from a2 beyond the probe threshold")
        return self._decisions[key]

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        self.selection, self.probe_rms_waves, self.selection_reason = self._decide(field, pilot)
        op = self._thin if self.selection == "thin" else self._ray
        assert op is not None
        return op(field, pilot)


def build_operator(
    system: LensSystem,
    glass: GlassProvider,
    chief: TraceResult,
    surface_index: int,
    wl_um: float,
    *,
    end_surface_index: int | None = None,
    out_s_mm: float | None = None,
    n_rays: int | None = None,
    jacobian_seed: JacobianSeed | None = None,
) -> HybridOperator:
    """``SurfaceOperatorFactory`` of the a3 hybrid (module docstring).

    The a2 operator is always built (it validates the arguments); a1 and the probe a2 only for a single
    surface whose chief ray is valid. ``n_rays`` applies to the a2 used for the result; the probe always
    uses ``A3_PROBE_GRID`` rays."""
    ray = inverse_aim.build_operator(
        system,
        glass,
        chief,
        surface_index,
        wl_um,
        end_surface_index=end_surface_index,
        out_s_mm=out_s_mm,
        n_rays=n_rays,
        jacobian_seed=jacobian_seed,
    )
    if end_surface_index is not None and end_surface_index != surface_index:
        return HybridOperator(ray, None, None, surface_index, "element mode: a1 is single-surface")
    if not bool(chief.valid[0]):
        return HybridOperator(ray, None, None, surface_index, "chief ray failed (vignetted): a1 rejects it")
    try:
        thin_op = thin.build_operator(system, glass, chief, surface_index, wl_um, out_s_mm=out_s_mm)
    except ValueError as err:
        return HybridOperator(ray, None, None, surface_index, f"a1 refused: {err}")
    probe_ray = inverse_aim.build_operator(
        system,
        glass,
        chief,
        surface_index,
        wl_um,
        out_s_mm=out_s_mm,
        n_rays=A3_PROBE_GRID,
        jacobian_seed=jacobian_seed,
    )
    return HybridOperator(ray, thin_op, probe_ray, surface_index, "")
