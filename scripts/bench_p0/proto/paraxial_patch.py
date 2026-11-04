"""Off-axis and tilted ideal lens operator, as a monkeypatch (optical-bench P0, experiment E1g, plan 196-203).

``src/`` is frozen in P0, so the §3.2 model lives here. M1 lane ``paraxial-offaxis`` owns the real change: contract
v1.16 adds the keyword ``chief`` to ``ParaxialOperatorFn``. Until then::

    from proto import paraxial_patch

    paraxial_patch.install()         # idempotent; replaces pipeline._Build._operator for PARAXIAL surfaces
    paraxial_patch.uninstall()       # restores the original method
    with paraxial_patch.patched():   # the same for a block
        cache = WavePipeline(system, glass, source, grid).build_cache()

Install before ``build_cache``: the operator is chosen when the cache is built and stays frozen in it, so a replay of a
cache built under the patch keeps the patch's operator, and one built before ``install()`` keeps v1.1's. ``install()``
is process-wide and not thread-aware, so call it before starting threads. ``-p proto.paraxial_patch`` (with
``scripts/bench_p0`` on ``PYTHONPATH``) installs it for a whole pytest session, xdist workers included.

The model
---------
The ray model is the authority: ``paraxial_element.deflect``'s local slope map ``t′ = t − h/f``. Parallel rays meet at
one point of the local plane z = f, stigmatically, at ``f/cos θ′`` along the outgoing chief, where θ′ is the angle of
the outgoing chief to the lens axis.

- **Old path**, ``|h| ≤ H_EPS_MM`` and ``θ ≤ THETA_EPS_RAD``: v1.1's operator, called unchanged, field bits identical.
  The wrapper adds only the replay warning below.
- **New path**, anything else, like ``surface_op/thin.py:15-23``: the grid is kept, the frame origin stays on the chief
  hit, the frame z becomes the outgoing chief and x, y follow ``transport_basis``. The prism term is carried by that
  frame and never appears in ``u``. The phase curvature (the OPL Hessian) comes from the same ``deflect`` through the
  parabasal 4×4: ``B = C·A⁻¹``, symmetrised, in the field's own axes, which for a collimated pencil is exactly
  ``−(cos θ′/f)·I`` for any h and θ. ``C`` alone would be astigmatic at h ≠ 0, because the kept grid has no A
  magnification (F34). The pilot takes the same block, ``Q′⁻¹ = Q⁻¹ + B``. A ``sphere_quad`` field, which is what the
  pipeline always passes (``_Build._apply``), folds B into ``ref_Q`` with ``u`` unchanged; ``plane`` and
  ``sphere_exact`` multiply ``u``.
- **Aperture mask**: v1.1's ``_aperture_mask`` on vertex-centred local coordinates, each field-plane point carried along
  the incoming chief to the lens plane. v1.1 centres it on the field.
- **Chief OPL** is ``−h²/(2f)`` from the tracer (``tracer.py:307``). The operator adds no piston.

Warnings (in ``PropResult.warnings``, so they reach ``cache.warnings`` and ``replay_warnings``)
--------------------------------------------------------------------------------------------
``paraxial_oblique``: (i) ``|cos θ′/cos θ − 1| > A_WARN_REL``: the grid does not hold the magnification
``ξ′ = ξ·cos θ′/cos θ``, also at θ = 0. (ii) a replay input tilted by θ_r against the frozen build's chief, with
``ρ²θ_r²/(2|f|) > λ/31``, on either path; θ_r is measured per call from the field and ρ is its support half-width.
``paraxial_large_h``: (iii) ``h⁴/(8|f|³) > λ/31``. These codes are not in ``WarningCode`` yet (v1.16).

Variants, for E1g's negative controls and its measurement of a limit
--------------------------------------------------------------------
``with paraxial_patch.variant(curvature="c"):`` uses C alone (F34). ``variant(input_rule="ray")`` is the ray model's
rule for a non-collimated input, ``Q′⁻¹ = C·A⁻¹ + (cos θ′/cos θ)·Re Q⁻¹ + i·Im Q⁻¹`` (the ``D·Q⁻¹·A⁻¹`` term of the 4×4
on the real part), where §3.2 keeps ``Q⁻¹ + C·A⁻¹``. E1g's result JSON records what the difference costs. The variant
is read when the build runs, and works on ``sphere_quad`` input only.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

import optray.wave.pipeline as pipeline
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, TraceResult
from optray.contracts.wave_types import Field, PilotState, PropResult, WaveWarning
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem, Surface
from optray.geometry.basis import transport_basis
from optray.geometry.frames import surface_frames
from optray.optics import paraxial_element
from optray.optics.paraxial_element import _aperture_mask
from optray.paraxial.parabasal import parabasal_matrices, tangent_bases

__all__ = [
    "A_WARN_REL",
    "H_EPS_MM",
    "PHASE_WARN_WAVES",
    "THETA_EPS_RAD",
    "ChiefAtSurface",
    "chief_at_surface",
    "install",
    "is_installed",
    "operator",
    "patched",
    "residual_tilt_rad",
    "uninstall",
    "variant",
]

F64 = NDArray[np.float64]

H_EPS_MM = 1e-12  # plan 198: both this and THETA_EPS_RAD must hold for the old path
THETA_EPS_RAD = 1e-9
A_WARN_REL = 1e-3  # plan 200 (i)
PHASE_WARN_WAVES = 1.0 / 31.0  # plan 200 (ii), (iii): λ/31
FRAME_DIR_TOL = 1e-9  # |field z − incoming chief|, as surface_op/thin.py

_variant = {"curvature": "cainv", "input_rule": "plan"}


@contextlib.contextmanager
def variant(curvature: str = "cainv", input_rule: str = "plan") -> Iterator[None]:
    """Build with another curvature rule for the block (module docstring)."""
    if curvature not in ("cainv", "c") or input_rule not in ("plan", "ray"):
        raise ValueError(f"unknown variant {curvature!r}, {input_rule!r}")
    before = dict(_variant)
    _variant.update(curvature=curvature, input_rule=input_rule)
    try:
        yield
    finally:
        _variant.update(before)


def _focal_length(surface: Surface) -> float:
    f = dict(surface.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
    if f == 0.0 or math.isnan(f):
        raise ValueError(f"PARAXIAL surface {surface.index} has invalid focal length {f}")
    return float(f)


@dataclass(frozen=True, eq=False)
class ChiefAtSurface:
    """The traced chief at one PARAXIAL surface: what contract v1.16's keyword ``chief`` will carry."""

    hit_local: F64  # chief hit in the surface frame
    d_in: F64
    d_out: F64
    rot: F64  # surface frame rotation, columns are the local axes
    origin: F64  # surface vertex
    basis_in: F64  # parabasal tangent basis (2, 3), input side
    block: F64  # the parabasal 4×4 of this surface in that basis
    wl_um: float

    @property
    def h_mm(self) -> float:
        return math.hypot(self.hit_local[0], self.hit_local[1])

    def _angle(self, d: F64) -> float:
        dl = d @ self.rot
        return math.atan2(math.hypot(dl[0], dl[1]), abs(dl[2]))

    @property
    def theta_in(self) -> float:
        return self._angle(self.d_in)

    @property
    def theta_out(self) -> float:
        return self._angle(self.d_out)

    @property
    def on_axis(self) -> bool:
        return self.h_mm <= H_EPS_MM and self.theta_in <= THETA_EPS_RAD


def chief_at_surface(
    system: LensSystem, chief: TraceResult, k: int, wl_um: float, glass: GlassProvider
) -> ChiefAtSurface:
    """``ChiefAtSurface`` of surface ``k``, from a one-ray ``chief`` trace of ``system`` without apertures."""
    row = k - chief.start_surface + 1
    if not 1 <= row < chief.dir.shape[0]:
        raise ValueError(f"chief ray does not cover surface {k}")
    m = np.asarray(surface_frames(system)[k].matrix, dtype=np.float64)
    rot, origin = m[:3, :3], m[:3, 3]
    d_in, d_out = (np.asarray(chief.dir[r, 0], dtype=np.float64) for r in (row - 1, row))
    return ChiefAtSurface(
        hit_local=(np.asarray(chief.pos[row, 0], dtype=np.float64) - origin) @ rot,
        d_in=d_in / np.linalg.norm(d_in),
        d_out=d_out / np.linalg.norm(d_out),
        rot=rot,
        origin=origin,
        basis_in=tangent_bases(system, chief)[row - 1][0],
        block=parabasal_matrices(system, chief, wl_um, glass)[row - 1],
        wl_um=wl_um,
    )


def residual_tilt_rad(field: Field) -> float:
    """Mean tilt of ``u`` against the field's reference: the phase of the lag-1 autocorrelation, per axis."""
    u = np.asarray(field.u, dtype=np.complex128)
    px = np.sum(np.conj(u[:, :-1]) * u[:, 1:])
    py = np.sum(np.conj(u[:-1, :]) * u[1:, :])
    if px == 0.0 or py == 0.0:
        return 0.0
    k0 = field.k0_per_mm
    return math.hypot(float(np.angle(px)) / (k0 * field.dx), float(np.angle(py)) / (k0 * field.dy))


def _replay_tilt_warning(field: Field, f: float, index: int) -> WaveWarning | None:
    """Limit (ii): ρ²θ_r²/(2|f|) > λ/31. A build's own input has θ_r ≈ 0, so only a tilted replay input trips it."""
    if math.isinf(f):
        return None
    theta_r = residual_tilt_rad(field)
    rho = max(pipeline._support_half_widths(field))
    opd = rho * rho * theta_r * theta_r / (2.0 * abs(f))
    if opd <= PHASE_WARN_WAVES * field.wl0_mm:
        return None
    text = (
        f"면 {index}: 입력 기울기 {theta_r * 1e3:.3g} mrad, 빔 반경 {rho:.3g} mm에서 이상 렌즈 위상 오차 {opd:.3g} mm"
    )
    return ("paraxial_oblique", text)  # type: ignore[return-value]


def _static_warnings(surface: Surface, chief: ChiefAtSurface, f: float) -> tuple[WaveWarning, ...]:
    """Limits (i) and (iii): they depend on the build's chief only."""
    out: list[WaveWarning] = []
    ratio = math.cos(chief.theta_out) / math.cos(chief.theta_in)
    if abs(ratio - 1.0) > A_WARN_REL:
        text = f"면 {surface.index}: 격자 배율 cos θ′/cos θ = {ratio:.5f}를 격자에 담지 않음"
        out.append(("paraxial_oblique", text))  # type: ignore[arg-type]
    if not math.isinf(f):
        large = chief.h_mm**4 / (8.0 * abs(f) ** 3)
        if large > PHASE_WARN_WAVES * chief.wl_um * 1e-3:
            text = f"면 {surface.index}: 편심 {chief.h_mm:.3g} mm에서 h⁴/(8f³) = {large:.3g} mm"
            out.append(("paraxial_large_h", text))  # type: ignore[arg-type]
    return tuple(out)


def _frame_from_axes(x: F64, y: F64, z: F64, origin: F64) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


class _OldPath:
    """v1.1's operator with its field untouched; adds only the replay warning (ii)."""

    model = "thin"

    def __init__(self, surface: Surface, f: float) -> None:
        self._op = paraxial_element.operator(surface)
        self._f = f
        self.surface_index = surface.index

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        warning = _replay_tilt_warning(field, self._f, self.surface_index)
        res = self._op(field, pilot)
        return res if warning is None else replace(res, warnings=(*res.warnings, warning))


class _NewPath:
    """The off-axis and tilted operator (module docstring)."""

    model = "thin"

    def __init__(self, surface: Surface, chief: ChiefAtSurface, f: float) -> None:
        self._surface = surface
        self._chief = chief
        self._f = f
        self.surface_index = surface.index
        a, c = chief.block[:2, :2], chief.block[2:, :2]
        block = c if _variant["curvature"] == "c" else c @ np.linalg.inv(a)
        self._hessian = 0.5 * (block + block.T)
        self._ray_input = _variant["input_rule"] == "ray"
        self._ratio = math.cos(chief.theta_out) / math.cos(chief.theta_in)
        self._warnings = _static_warnings(surface, chief, f)

    def _local_xy(self, x: F64, y: F64, ex: F64, ey: F64, ez: F64, o: F64) -> tuple[F64, F64]:
        """Vertex-centred lens-plane coordinates of field-plane points, carried along the incoming chief."""
        pl = (o + x[..., None] * ex + y[..., None] * ey - self._chief.origin) @ self._chief.rot
        dl = ez @ self._chief.rot
        t = -pl[..., 2] / dl[2]
        return pl[..., 0] + t * dl[0], pl[..., 1] + t * dl[1]

    def _fold(self, q: NDArray[np.complex128], hessian: F64) -> NDArray[np.complex128]:
        q_inv = np.linalg.inv(np.asarray(q))
        if self._ray_input:
            q_inv = self._ratio * q_inv.real + 1j * q_inv.imag
        return np.linalg.inv(q_inv + hessian)

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        if field.representation == "pupil_dc":
            raise ValueError("PARAXIAL operator needs a spatial field, not pupil_dc")
        if self._ray_input and field.representation != "sphere_quad":
            raise ValueError("variant input_rule='ray' works on sphere_quad input only")
        chief = self._chief
        m = np.asarray(field.frame.matrix, dtype=np.float64)
        ex, ey, ez, o = m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3]
        if np.max(np.abs(ez - chief.d_in)) > FRAME_DIR_TOL:
            raise ValueError(f"PARAXIAL operator {self.surface_index}: field z {ez} is not the chief ray {chief.d_in}")
        to_tangent = chief.basis_in @ np.stack([ex, ey]).T
        hessian = to_tangent.T @ self._hessian @ to_tangent

        ny, nx = field.u.shape
        x = ((np.arange(nx) - nx // 2) * field.dx)[None, :] * np.ones((ny, 1))
        y = ((np.arange(ny) - ny // 2) * field.dy)[:, None] * np.ones((1, nx))
        mask = np.ones((ny, nx))
        if self._surface.apertures:
            xl, yl = self._local_xy(x, y, ex, ey, ez, o)
            for ap in self._surface.apertures:
                mask = mask * _aperture_mask(ap, xl, yl, field.dx, field.dy)

        ref_q = field.ref_Q
        if field.representation == "sphere_quad":
            assert ref_q is not None
            ref_q = self._fold(ref_q, hessian)
            u = field.u * mask
        else:
            quad = hessian[0, 0] * x * x + 2.0 * hessian[0, 1] * x * y + hessian[1, 1] * y * y
            u = field.u * np.exp(-0.5j * field.k0_per_mm * quad) * mask
        x_out, y_out = transport_basis(np.stack([ex, ey]), ez, chief.d_out, False)
        frame = _frame_from_axes(x_out, y_out, chief.d_out, o)
        warning = _replay_tilt_warning(field, self._f, self.surface_index)
        return PropResult(
            field=replace(field, u=u.astype(np.complex64), ref_Q=ref_q, frame=frame),
            pilot=PilotState(self._fold(pilot.Q, hessian), pilot.s_mm, pilot.n, pilot.wl0_um, frame),
            warnings=self._warnings if warning is None else (*self._warnings, warning),
        )


def operator(surface: Surface, chief: ChiefAtSurface | None = None) -> _OldPath | _NewPath:
    """The ``SurfaceOperator`` of a PARAXIAL surface, in the shape of contract v1.16's ``ParaxialOperatorFn``.

    ``chief=None`` or a chief within the old-path thresholds gives v1.1's field bits, anything else the new path."""
    f = _focal_length(surface)
    if chief is None or chief.on_axis:
        return _OldPath(surface, f)
    return _NewPath(surface, chief, f)


_ORIGINAL = pipeline._Build._operator


def _patched_operator(self, op, seed, out_s_mm=None):
    if op.kind != "paraxial":
        return _ORIGINAL(self, op, seed, out_s_mm)
    chief = chief_at_surface(self.free, self.chief, op.first, self.wl, self.pipe.glass)
    return operator(self.surfaces[op.first], chief)


def install() -> None:
    """Replace ``pipeline._Build._operator`` for PARAXIAL surfaces; idempotent (module docstring)."""
    pipeline._Build._operator = _patched_operator


def uninstall() -> None:
    """Restore the original ``_Build._operator``; idempotent. Caches built meanwhile keep their operators."""
    pipeline._Build._operator = _ORIGINAL


def is_installed() -> bool:
    return pipeline._Build._operator is _patched_operator


@contextlib.contextmanager
def patched(active: bool = True) -> Iterator[None]:
    """The patch on (``active``) or off for the block, then the previous state back."""
    was = is_installed()
    (install if active else uninstall)()
    try:
        yield
    finally:
        (install if was else uninstall)()


def pytest_configure(config) -> None:
    """``pytest -p proto.paraxial_patch``: the whole session runs under the patch."""
    install()
