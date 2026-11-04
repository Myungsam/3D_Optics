"""Vector field on the fringe job: plan §3.5 lines 296-301, §6.8 lines 706-707, row E7 line 411; lane sheet p0-vector.

``E_a = E_x e_x + E_y e_y`` in the arm's transported basis, summed as bench 3-vectors over the arms. ``Field`` stays
the scalar contract: two of them make a ``VectorField``. What is measured belongs to ``e7_vector.py``. Usable alone
after ``import common``::

    from proto.fringe_job import JobConfig
    from proto.vector_field import VectorSource, half_wave, run_vector_scene

    source = VectorSource(inserts={1: (("BS2:T", half_wave(math.pi / 4)),)})    # x in, arm 1 turned to y
    result = run_vector_scene(s_s(d_um=132.5), JobConfig(surface_model="straight"), source)
    result.intensity, result.arm_intensity, result.mutual                       # as fringe_job.FringeResult

``VectorSource``
    ``jx``, ``jy``: the input in the source's local x, y (``Source.x_axis``, ``direction × x_axis``). ``y_field``:
    ``None`` is one scalar propagation and Jones at the output; ``"same"``, ``"theta"``, ``"zero"`` replay each
    component (plan line 298): y with the x amplitude, with an emission half angle of ``y_theta_scale``·θ, or with a 0
    field. ``inserts`` maps an arm's index among ``scene.arms_at(detector)`` to ``(token, J)``: the 2×2 ``J`` acts in
    the arm's local basis behind that path token (``waveplate``, ``half_wave``, ``quarter_wave``). ``jones``:
    ``"uniform"`` is the chief value at the end of the job (plan line 299, a uniform element), ``"emitter"`` the same
    multiplied per emitter with that emitter's chief direction, ``"map"`` per pixel from a 64² fan. ``defect`` plants
    a bug (below).

Chain (``arm_jones``)
    Mirror and splitter reflection are the conductor's ``E′ = −reflect(E)``, ``diag(−1, +1)`` in the basis of
    ``geometry/basis.py`` (x′ = reflect(x), y′ = z′ × x′). A splitter's ``r = i√R`` stays in the job's ``c_a``.
    Transmission and an ideal lens on the chief are the identity. ``local`` is that product and holds exact ±1 on a
    mirror path, so a single arm's norm is exactly 1.0 and its intensity keeps its bits. ``chain`` is the same physics
    as a bench 3×3 product, with no basis in it for a mirror, and the two meet in ``test_e7``; ``basis`` meets the
    pipeline's own ``Field.frame`` there too. The chain only knows flat mirrors, splitters and identity parts: a
    uniform element, as S-S and S-TS have.

Sum
    With ``p_a`` the arm's bench vector, ``I = Σ_c |Σ_a p_{a,c} U_a|²`` (plan line 300) is, on a uniform element,
    ``Σ_a |p_a|² |U_a|² + 2 Re Σ_{a<b} (p_a·p_b*) U_a U_b*``. ``run_vector_scene`` keeps the job's own
    ``arm_intensity`` and ``mutual`` in that second form, so ``metrics`` and every level of the job read as before and
    no level has to know the field has components. ``LiteralSum`` is the first form, per emitter and wavelength, with
    an arm phase step for a V from intensities alone: the job's cross-check on L0, ``test_e7`` and ``e7_vector.py``
    hold the two against each other. Two replays give each arm one ``U`` per component and each pair up to four terms;
    a term whose Jones product is below ``FACTOR_ZERO`` is not computed, which is why co-polarized arms cost two pair
    terms and an arm that mixes x and y four.

Routes and what they cost
    ``"uniform"`` runs ``fringe_job.run_job`` untouched and multiplies at the end. ``"emitter"`` and ``"map"`` wrap
    ``fringe_job._emitter_terms`` and multiply each emitter's terms. Two replays and ``LiteralSum`` run
    ``_replay_terms``, the same steps as ``_emitter_terms`` for each component. The wrap goes through ``fringe_job``'s
    module global for the duration of the job: one job at a time per process. On L5 ``"uniform"``, ``"emitter"`` and
    ``"map"`` follow the job as it stands. Two replays take y's own on-axis replay once per node and arm, then shift it
    per emitter as the job shifts x: the y amplitude holds the same J and tilt (``_l5_y_envelopes``). ``LiteralSum``
    refuses L5.

Emitter tilt (``jones="emitter"``)
    An off-axis emitter's ray leaves along ``d_e``; its input vector is the source axes turned by the minimal rotation
    from the axis to ``d_e``, which has a part along the chief. Plan line 299 takes the chief value instead, which
    puts exactly 0 in an orthogonal pair; this route says what that leaves out, for the HWP pair about ``⟨α_x²⟩ =
    a²/(12 f²)``.

Jones map (``jones="map"``)
    ``fan_jones_map``: 64² f64 rays of the on-axis emitter through the folded path, each with its own vector (the
    conductor at a mirror, the minimal rotation at a lens), landing on the arm's frame plane, then per pixel by
    ``griddata``, once per arm and at the centre wavelength. ``defining_surface`` is plan line 299's plane. Past it
    the map gives way to the chief value with warning ``jones_map_degenerate``: **the plan's matching by ray direction
    is not implemented here**, since no E7 scene comes near (``e7_vector`` records the margin). Inserts are refused on
    this route.

Planted defects (``VectorSource.defect``)
    ``no_pair_factor``: the interference term keeps its scalar value, so V does not move. ``no_conj``: ``p_a·p_b``
    without the conjugate; linear states see nothing, a circular pair stays at full V. ``drop_arm``: arm 1's power
    goes with the pair factor, so V = 0 for the wrong reason. ``mirror_plus``: ``+reflect`` at a mirror, invisible on
    balanced arms. ``y_as_x``: the y component replays the x amplitude. ``double_replay``: each component replayed and
    evaluated twice, the clock's control.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import griddata

from optray.contracts.optics_types import RayBundle
from optray.contracts.source_imaging_types import LedSource
from optray.contracts.wave_types import FIELD_DTYPE, Field
from optray.geometry.basis import min_rotation, transport_basis
from optray.trace.tracer import trace
from proto import accel
from proto import compose as cmp
from proto import fringe_job as fj
from proto.bridge import _free, emitter_input
from proto.fringe_job import FringeResult, JobConfig, JobPlan
from tests.data.bench_scenes import Arm, Scene

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]

FACTOR_ZERO = 1e-14  # a Jones product below this is rounding: its pair term is not computed
MAP_RAYS = 64  # plan line 299
MAP_REACH_THETA = 3.5  # the fan reaches this many 1/e² half angles of the emission
MAP_CONDITION = 1e-3  # plan line 299: the last surface with |det A| ≥ this × the path's largest
DEFECTS = frozenset({"no_pair_factor", "no_conj", "drop_arm", "mirror_plus", "y_as_x", "double_replay"})
JONES_ROUTES = frozenset({"uniform", "emitter", "map"})
Y_FIELDS = (None, "same", "theta", "zero")
ARM_STEPS = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)  # LiteralSum's phase step on the last arm


def _unit(v: Any) -> F64:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


# --- elements ------------------------------------------------------------------------------------------------------


def waveplate(phi_rad: float, delta_rad: float) -> C128:
    """Plan §6.7: ``J = R(φ) diag(1, e^{−iδ}) R(−φ)``, D18's sign: the slow axis lags as a longer path does."""
    c, s = math.cos(phi_rad), math.sin(phi_rad)
    r = np.array([[c, -s], [s, c]], dtype=np.complex128)
    return r @ np.diag([1.0 + 0.0j, complex(math.cos(delta_rad), -math.sin(delta_rad))]) @ r.T


def half_wave(phi_rad: float) -> C128:
    """``ψ → 2φ − ψ``."""
    return waveplate(phi_rad, math.pi)


def quarter_wave(phi_rad: float) -> C128:
    return waveplate(phi_rad, 0.5 * math.pi)


# --- the chain of one arm ------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ArmJones:
    """One arm on its chief ray; see the module docstring."""

    local: C128  # (2, 2): output (e_x, e_y) components per unit input x, y
    basis: F64  # (2, 3): rows e_x, e_y at the end of the arm, bench
    direction: F64  # (3,): chief direction at the end, bench
    chain: C128  # (3, 3): bench vector in, bench vector out
    reflections: int

    def vector(self, state: Sequence[complex]) -> C128:
        """Bench 3-vector at the end of the arm of the input ``(E_x, E_y)``."""
        p = self.local @ np.asarray(state, dtype=np.complex128)
        return p[0] * self.basis[0] + p[1] * self.basis[1]

    def norm(self, state: Sequence[complex]) -> float:
        """``|p|²`` in the local basis, so that exact ±1 entries give exactly 1.0 (no rounding of ``basis`` in it)."""
        p = self.local @ np.asarray(state, dtype=np.complex128)
        return float(p[0].real ** 2 + p[0].imag ** 2 + p[1].real ** 2 + p[1].imag ** 2)


def source_axes(scene: Scene) -> tuple[F64, F64, F64]:
    """The source's local x and y and its direction, bench."""
    d = _unit(scene.source.direction)
    x = _unit(scene.source.x_axis)
    return x, np.cross(d, x), d


def arm_jones(
    scene: Scene, arm: Arm, inserts: Sequence[tuple[str, C128]] = (), *, mirror_sign: float = -1.0
) -> ArmJones:
    """The arm's chain from its path tokens and the parts' normals. ``mirror_sign=+1`` is the planted ``+reflect``."""
    x, y, d = source_axes(scene)
    basis = np.stack([x, y])
    local = np.eye(2, dtype=np.complex128)
    chain = np.eye(3, dtype=np.complex128)
    fold = np.diag([-1.0 + 0.0j, 1.0 + 0.0j]) if mirror_sign < 0.0 else np.diag([1.0 + 0.0j, -1.0 + 0.0j])
    reflections = 0
    unknown = {token for token, _ in inserts} - set(arm.path)
    if unknown:
        raise ValueError(f"inserts name tokens {sorted(unknown)} that are not on the arm {arm.path}")
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            normal = _unit(scene.part(part_id).normal)
            d2 = d - 2.0 * float(d @ normal) * normal
            basis = transport_basis(basis, d, d2, True)
            chain = mirror_sign * (np.eye(3) - 2.0 * np.outer(normal, normal)) @ chain
            local = fold @ local
            d = d2
            reflections += 1
        for at, matrix in inserts:
            if at == token:
                j = np.asarray(matrix, dtype=np.complex128)
                local = j @ local
                frame = np.stack([basis[0], basis[1], d])
                full = np.eye(3, dtype=np.complex128)
                full[:2, :2] = j
                chain = frame.T @ full @ frame @ chain
    return ArmJones(local, basis, d, chain, reflections)


def plan_jones(plan: JobPlan, source: VectorSource) -> list[ArmJones]:
    """``arm_jones`` of the job's arms; a rejected arm has none."""
    arms = plan.scene.arms_at(plan.scene.detector.id)
    sign = 1.0 if source.defect == "mirror_plus" else -1.0
    return [
        arm_jones(plan.scene, arms[arm.index], source.inserts.get(arm.index, ()), mirror_sign=sign) for arm in plan.arms
    ]


# --- the source ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorSource:
    """How the source is polarized and what each arm adds (module docstring). The default is x, one propagation."""

    jx: complex = 1.0 + 0.0j
    jy: complex = 0.0 + 0.0j
    y_field: str | None = None
    y_theta_scale: float = 0.75
    inserts: Mapping[int, tuple[tuple[str, C128], ...]] = field(default_factory=dict)
    jones: str = "uniform"
    defect: str | None = None

    def __post_init__(self) -> None:
        if self.y_field not in Y_FIELDS:
            raise ValueError(f"unknown y_field {self.y_field!r}; known: {Y_FIELDS}")
        if self.jones not in JONES_ROUTES:
            raise ValueError(f"unknown jones route {self.jones!r}; known: {sorted(JONES_ROUTES)}")
        if self.defect is not None and self.defect not in DEFECTS:
            raise ValueError(f"unknown defect {self.defect!r}; known: {sorted(DEFECTS)}")
        if self.y_field is not None and self.jones != "uniform":
            raise ValueError("two replays take the chief value (jones='uniform')")

    @property
    def components(self) -> tuple[tuple[complex, complex], ...]:
        """The states that each get their own propagation."""
        if self.y_field is None:
            return ((self.jx, self.jy),)
        return ((self.jx, 0.0j), (0.0j, self.jy))


@dataclass(frozen=True, eq=False)
class VectorField:
    """Plan §3.5: two contract ``Field``s on one grid. ``y=None`` has no y component and costs nothing."""

    x: Field
    y: Field | None = None

    def __post_init__(self) -> None:
        if self.y is None:
            return
        for name in ("dx", "dy", "wl0_um", "n", "s_mm", "representation", "ref_R", "frame"):
            if getattr(self.x, name) != getattr(self.y, name):
                raise ValueError(f"VectorField components differ in {name}")
        if self.x.u.shape != self.y.u.shape:
            raise ValueError(f"VectorField shapes differ: {self.x.u.shape}, {self.y.u.shape}")

    @property
    def fields(self) -> tuple[Field, ...]:
        return (self.x,) if self.y is None else (self.x, self.y)

    def intensity(self) -> F64:
        """``|u_x|² + |u_y|²`` of the fields, f64: the bits of ``|u_x|²`` when y is ``None`` or 0."""
        total = np.zeros(self.x.u.shape)
        for f in self.fields:
            u = np.asarray(f.u)
            total = total + u.real.astype(np.float64) ** 2 + u.imag.astype(np.float64) ** 2
        return total


def arm_tables(
    jones: Sequence[ArmJones], source: VectorSource
) -> tuple[list[C128], list[F64], dict[tuple[int, int], C128]]:
    """Per arm the bench vector and norm of each propagated component, per pair ``G[i, j] = p_{a,i}·p_{b,j}*``."""
    vectors = [np.stack([j.vector(state) for state in source.components]) for j in jones]
    norms = [np.array([j.norm(state) for state in source.components]) for j in jones]
    tables: dict[tuple[int, int], C128] = {}
    for a in range(len(jones)):
        for b in range(a + 1, len(jones)):
            if source.defect == "no_pair_factor":
                tables[(a, b)] = np.diag(np.sqrt(norms[a] * norms[b])).astype(np.complex128)
            elif source.defect == "no_conj":
                tables[(a, b)] = vectors[a] @ vectors[b].T
            else:
                tables[(a, b)] = vectors[a] @ vectors[b].conj().T
    if source.defect == "drop_arm" and len(jones) > 1:
        norms[1] = np.zeros_like(norms[1])
        tables = {pair: np.zeros_like(table) for pair, table in tables.items()}
    return vectors, norms, tables


# --- wrapping the job ----------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _patched_terms(terms: Callable[..., tuple]) -> Iterator[None]:
    original = fj._emitter_terms
    fj._emitter_terms = terms
    try:
        yield
    finally:
        fj._emitter_terms = original


def _multiplied_terms(
    factor_of: Callable[[tuple[int, int], int], complex | C128], norm_maps: Sequence[F64] | None = None
) -> Callable[..., tuple]:
    """``fringe_job._emitter_terms`` with each emitter's pair terms multiplied by their Jones factor."""
    original = fj._emitter_terms

    def terms(plan, node, built, luts, interp, index, l5=None):
        intensities, pairs, seconds, notes, replays = original(plan, node, built, luts, interp, index, l5)
        start = time.perf_counter()
        pairs = {pair: factor_of(pair, index) * term for pair, term in pairs.items()}
        if norm_maps is not None:
            intensities = [n * part for n, part in zip(norm_maps, intensities, strict=True)]
        seconds["jones"] = seconds.get("jones", 0.0) + time.perf_counter() - start
        return intensities, pairs, seconds, notes, replays

    return terms


@dataclass(eq=False)
class LiteralSum:
    """Plan line 300 as written: ``Σ_c |Σ_a E_{a,c}|²`` at the arm phase steps ``ARM_STEPS`` on the last arm, so a V
    comes from intensities alone (``metrics.four_step``). L0 only: the sum needs each wavelength's own ``U_a``."""

    images: F64 | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, weight: float, fields: Sequence[C128]) -> None:
        """``fields``: per arm, the bench components ``(3, ny, nx)``. The job's emitters run on its pool, so the sum
        takes a lock, and on more than one thread its order, hence its last bits, follow the pool."""
        rest = np.sum(fields[:-1], axis=0) if len(fields) > 1 else 0.0
        parts = []
        for step in ARM_STEPS:
            total = rest + step * fields[-1]
            parts.append(weight * np.sum(total.real**2 + total.imag**2, axis=0))
        with self._lock:
            if self.images is None:
                self.images = np.zeros((len(ARM_STEPS), *fields[0].shape[1:]))
            for k, part in enumerate(parts):
                self.images[k] += part


def _pair_term(
    plan: JobPlan,
    node: int,
    a: cmp.ArmAtDetector,
    b: cmp.ArmAtDetector,
    pair: tuple[int, int],
    sigma_k: float,
    weight_k: float,
    luts: Mapping,
    tau_ab: F64 | None,
    isoplanatic: bool,
) -> tuple[C128, str]:
    """One pair term as ``fringe_job._emitter_terms`` makes it, for any two evaluated fields. ``isoplanatic``: L5, whose
    envelopes hold no τ."""
    primed = tau_ab if "L1p" in plan.config.levels or isoplanatic else None
    if plan.uses_lut:
        return accel.lut_term(a, b, luts[pair][node], sigma_k, primed, residual_holds_tau=not isoplanatic), "lut"
    if plan.is_l0 or plan.band.monochromatic or plan.l3_off:
        term = weight_k * cmp.pair_mutual(a, b)
        if isoplanatic and tau_ab is not None:
            term = term * np.exp(-2j * np.pi * sigma_k * tau_ab)
        keep = fj._keep_mask(plan, pair, 1e3 * cmp.opd_map(a, b), tau_ab)
        return (term if keep is None else np.where(keep, term, 0.0)), "compose"
    return fj._direct_l1(plan, node, a, b, pair, primed, sigma_k, residual_holds_tau=not isoplanatic), "compose"


def _replay_terms(
    source: VectorSource,
    vectors: Sequence[C128],
    norms: Sequence[F64],
    tables: Mapping[tuple[int, int], C128],
    y_input: Callable[[Any, Any, float, tuple[float, float], Field | None], Field] | None,
    literal: LiteralSum | None,
) -> Callable[..., tuple]:
    """``fringe_job._emitter_terms`` over the components: each gets its replay, its evaluation and its pair terms."""
    y_envelopes: dict[int, list[tuple[accel.ShiftedEnvelope, cmp.ArmAtDetector]]] = {}
    y_lock = threading.Lock()

    def terms(plan, node, built, luts, interp, index, l5=None):
        config = plan.config
        seconds: dict[str, float] = {}
        notes: list[str] = []
        sigma_k = float(plan.node_sigma[node])
        xy = (float(plan.emitters[index, 0]), float(plan.emitters[index, 1]))
        at: list[list[cmp.ArmAtDetector]] = []
        replays = 0
        inputs: dict[Any, Field] = {}  # arms on the same plane share one emitter field, each component
        inputs_y: dict[Any, Field] = {}
        for k, (arm, b) in enumerate(zip(plan.arms, built, strict=True)):
            if l5 is not None:
                start = time.perf_counter()
                shift = arm.l5.shift_mm[index]
                envelope, at0 = l5[k]
                evaluated = [replace(at0, amp=envelope.at(float(shift[0]), float(shift[1])))]
                if y_input is not None:
                    with y_lock:
                        if node not in y_envelopes:
                            y_envelopes[node] = _l5_y_envelopes(plan, built, y_input)
                    envelope_y, at0_y = y_envelopes[node][k]
                    evaluated.append(replace(at0_y, amp=envelope_y.at(float(shift[0]), float(shift[1]))))
                fj._timed(seconds, "l5", start)
                at.append(evaluated)
                continue
            wl = b.path.source.wl_um
            start = time.perf_counter()
            key = id(arm.fields) if arm.fields is not None else arm.index
            fin = inputs.get(key)
            if fin is None and (index != plan.center_index or y_input is not None):
                fin = inputs[key] = (
                    arm.fields.field(wl, xy)
                    if arm.fields is not None
                    else emitter_input(b.path, arm.plane, plan.led, wl, xy, plan.na)[0]
                )
            fin_y = inputs_y.get(key)
            if fin_y is None and y_input is not None:
                fin_y = inputs_y[key] = y_input(arm, b, wl, xy, fin)
            fj._timed(seconds, "input", start)
            start = time.perf_counter()
            f_x = b.field if index == plan.center_index else b.replay(fin)
            f_y = None if fin_y is None else b.replay(fin_y)
            if source.defect == "double_replay":
                replays += (0 if index == plan.center_index else 1) + (0 if fin_y is None else 1)
                f_x = b.field if index == plan.center_index else b.replay(fin)
                f_y = None if fin_y is None else b.replay(fin_y)
            fj._timed(seconds, "replay", start)
            replays += (0 if index == plan.center_index else 1) + (0 if fin_y is None else 1)
            if index != plan.center_index or fin_y is not None:
                notes.extend(code for code, _ in b.cache.replay_warnings())
            start = time.perf_counter()
            evaluated = [
                cmp.evaluate_arm(cmp.Arm(f, b.opl_mm, arm.coeff), plan.det, order=config.order, cache=interp)
                for f in VectorField(f_x, f_y).fields * (2 if source.defect == "double_replay" else 1)
            ][: 1 if f_y is None else 2]
            fj._timed(seconds, "compose", start)
            for one in evaluated:
                notes.extend(one.warnings)
            at.append(evaluated)

        start = time.perf_counter()
        weight_k = float(plan.hats[node].sum())
        intensities = []
        for k, evaluated in enumerate(at):
            part = weight_k * norms[k][0] * evaluated[0].intensity()
            for c in range(1, len(evaluated)):
                part = part + weight_k * norms[k][c] * evaluated[c].intensity()
            intensities.append(part)
        fj._timed(seconds, "compose", start)

        if literal is not None:
            start = time.perf_counter()
            per_arm = [
                sum(vectors[k][c][:, None, None] * e.u() for c, e in enumerate(evaluated))
                for k, evaluated in enumerate(at)
            ]
            literal.add(weight_k / plan.emitters.shape[0], per_arm)
            fj._timed(seconds, "literal", start)

        pair_terms: dict[tuple[int, int], C128] = {}
        if plan.zero_mutual:
            return intensities, pair_terms, seconds, notes, replays
        for pair, table in tables.items():
            a, b = pair
            tau_ab = None
            if plan.arms[a].tau is not None and index != plan.center_index:
                start = time.perf_counter()
                if l5 is None:
                    tau_ab = accel.tau_values(
                        plan.arms[a].tau.coeffs[index], *plan.arms[a].tau_basis
                    ) - accel.tau_values(plan.arms[b].tau.coeffs[index], *plan.arms[b].tau_basis)
                else:
                    tau_ab = accel.tilt_values(
                        plan.arms[a].l5.tilt_um[index], *plan.arms[a].tau_basis
                    ) - accel.tilt_values(plan.arms[b].l5.tilt_um[index], *plan.arms[b].tau_basis)
                fj._timed(seconds, "trace", start)
            total: C128 | None = None
            for (i, j), g in np.ndenumerate(table):
                if abs(g) <= FACTOR_ZERO:
                    continue
                start = time.perf_counter()
                piece, name = _pair_term(
                    plan, node, at[a][i], at[b][j], pair, sigma_k, weight_k, luts, tau_ab, l5 is not None
                )
                total = g * piece if total is None else total + g * piece
                fj._timed(seconds, name, start)
            pair_terms[pair] = np.zeros(plan.det.shape, np.complex128) if total is None else total
        return intensities, pair_terms, seconds, notes, replays

    return terms


def _l5_y_envelopes(
    plan: JobPlan, built: Sequence[Any], y_input: Callable[..., Field]
) -> list[tuple[accel.ShiftedEnvelope, cmp.ArmAtDetector]]:
    """``fringe_job._l5_envelopes`` for the y component: its own on-axis replay, one per arm of this node."""
    out = []
    origin = (0.0, 0.0)
    for arm, b in zip(plan.arms, built, strict=True):
        wl = b.path.source.wl_um
        fin = (
            arm.fields.field(wl, origin)
            if arm.fields is not None
            else emitter_input(b.path, arm.plane, plan.led, wl, origin, plan.na)[0]
        )
        f_y = b.replay(y_input(arm, b, wl, origin, fin))
        _, _, _, cos_theta = cmp.frame_coordinates(f_y.frame, plan.det)
        envelope = accel.ShiftedEnvelope(f_y, *arm.tau_basis, math.sqrt(cos_theta))
        at0 = cmp.evaluate_arm(cmp.Arm(f_y, b.opl_mm, arm.coeff), plan.det, order=plan.config.order, cache=plan.interp)
        out.append((envelope, at0))
    return out


def _y_inputs(plan: JobPlan, source: VectorSource) -> Callable[..., Field]:
    """The y component's input per emitter (plan line 298), keeping what depends only on the plane, per plane."""
    if plan.led is None:
        raise ValueError("a separate y input needs an LED source")
    led_y: LedSource = replace(plan.led, pattern_param=float(plan.led.pattern_param) * source.y_theta_scale)
    fields = {
        id(arm.fields): accel.EmitterFields(
            arm.plane,
            replace(led_y, distance_mm=float((arm.path if arm.twin is None else arm.twin.straight).source.distance_mm)),
            plan.na,
        )
        for arm in plan.arms
        if arm.fields is not None
    }

    def make(arm, b, wl: float, xy: tuple[float, float], fin_x: Field) -> Field:
        if source.y_field == "same" or source.defect == "y_as_x":
            return fin_x
        if source.y_field == "zero":
            return replace(fin_x, u=np.zeros(fin_x.u.shape, FIELD_DTYPE))
        if arm.fields is None:
            return emitter_input(b.path, arm.plane, led_y, wl, xy, plan.na)[0]
        return fields[id(arm.fields)].field(wl, xy)

    return make


# --- emitter tilt --------------------------------------------------------------------------------------------------


def emitter_tilt_factors(plan: JobPlan, jones: Sequence[ArmJones], source: VectorSource) -> dict[tuple[int, int], C128]:
    """``g_ab(e)`` per emitter: each emitter's input vector along its own chief through the first element."""
    x, y, d = source_axes(plan.scene)
    src = np.asarray(plan.scene.source.position, dtype=np.float64)
    first = plan.scene.part(plan.scene.arms[0].path[0].partition(":")[0]).position
    target = np.asarray(first, dtype=np.float64)
    rows = np.stack([x, y])
    n_e = plan.emitters.shape[0]
    inputs = np.empty((n_e, 3), np.complex128)
    for k, (xe, ye) in enumerate(plan.emitters):
        turned = min_rotation(rows, d, _unit(target - (src + xe * x + ye * y)))
        inputs[k] = source.jx * turned[0] + source.jy * turned[1]
    out: dict[tuple[int, int], C128] = {}
    for a in range(len(jones)):
        for b in range(a + 1, len(jones)):
            ea, eb = inputs @ jones[a].chain.T, inputs @ jones[b].chain.T
            out[(a, b)] = np.sum(ea * eb.conj(), axis=1)
    return out


# --- Jones map -----------------------------------------------------------------------------------------------------


def defining_surface(det_a: Sequence[float]) -> tuple[int, bool]:
    """Plan line 299's definition plane: the last surface with ``|det A| ≥ 1e-3·|det A|_max``, and whether that leaves
    surfaces behind it (the warning ``jones_map_degenerate``)."""
    values = np.asarray(det_a, dtype=np.float64)
    good = np.flatnonzero(values >= MAP_CONDITION * float(values.max()))
    last = int(good[-1])
    return last, last != values.size - 1


def _rotate_rays(v: C128, d: F64, d2: F64) -> C128:
    """Rodrigues as ``geometry.basis.min_rotation``, per ray, on complex vectors."""
    a = np.cross(d, d2)
    c = np.sum(d * d2, axis=1, keepdims=True)
    return c * v + np.cross(a, v) + np.sum(a * v, axis=1, keepdims=True) * a / (1.0 + c)


def _fan_det_a(pos: F64, direction: F64, n: int) -> float:
    """``|det A|`` of the fan behind a surface: the beam's cross-section per launch cell, median over the cells, so the
    tilt of a mirror does not count."""
    grid = pos.reshape(n, n, 3)
    area = np.cross(grid[:-1, 1:] - grid[:-1, :-1], grid[1:, :-1] - grid[:-1, :-1])
    return float(np.median(np.abs(np.sum(area * direction.reshape(n, n, 3)[:-1, :-1], axis=2))))


@dataclass(frozen=True, eq=False)
class ArmMap:
    """One arm's Jones map at the detector's pixels."""

    vector: C128  # (3, ny, nx), bench
    det_a: tuple[float, ...]
    defining_index: int
    degenerate: bool


def fan_jones_map(plan: JobPlan, k: int, jones: ArmJones, source: VectorSource, *, n: int = MAP_RAYS) -> ArmMap:
    """The module docstring's map of arm ``k``."""
    if source.inserts:
        raise ValueError("the Jones map route refuses inserts: its rays know mirrors and lenses")
    arm = plan.arms[k]
    built = plan.centre_arms[k]
    path = arm.path
    theta = float(plan.scene.source.theta_rad)
    t = np.linspace(-MAP_REACH_THETA, MAP_REACH_THETA, n) * theta
    tx, ty = np.meshgrid(t, t)
    pos = np.zeros((n * n, 3))
    pos[:, 2] = -float(path.source.distance_mm)
    direction = np.stack([tx.ravel(), ty.ravel(), np.ones(n * n)], axis=1)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    result = trace(_free(path.system), RayBundle(pos, direction, plan.band.center_um), path.glass)
    if not bool(np.all(result.valid)):
        raise ValueError(f"Jones fan ray failed at surface {int(result.fail_surface[int(np.argmin(result.valid))])}")
    axis = np.array([0.0, 0.0, 1.0])
    state = source.jx * np.array([1.0, 0.0, 0.0]) + source.jy * np.array([0.0, 1.0, 0.0])
    v = _rotate_rays(np.tile(state, (n * n, 1)), np.tile(axis, (n * n, 1)), direction)
    d = direction
    det_a = []
    for surface in range(result.pos.shape[0]):
        d2 = result.dir[surface]
        if path.origin[surface].role == "mirror":
            normal = d - d2
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            v = -(v - 2.0 * np.sum(v * normal, axis=1, keepdims=True) * normal)
        else:
            v = _rotate_rays(v, d, d2)
        d = d2
        det_a.append(_fan_det_a(result.pos[surface], d2, n))
    index, degenerate = defining_surface(det_a)
    matrix = np.asarray(built.field_path.frame.matrix, dtype=np.float64)
    rot, origin = matrix[:3, :3], matrix[:3, 3]
    z = rot[:, 2]
    last_pos = result.pos[-1]
    hit = last_pos + ((origin - last_pos) @ z / (d @ z))[:, None] * d
    local = (hit - origin) @ rot[:, :2]
    bench = v @ np.asarray(path.T_path, dtype=np.float64)[:3, :3].T
    xi, eta, _, _ = cmp.frame_coordinates(built.field.frame, plan.det)
    chief = jones.vector((source.jx, source.jy))
    shape = plan.det.shape
    if degenerate:
        return ArmMap(np.broadcast_to(chief[:, None, None], (3, *shape)), tuple(det_a), index, degenerate)
    values = griddata(local, bench, (xi.ravel(), eta.ravel()), method="linear")
    values = np.where(np.isfinite(values.real), values, chief)  # outside the fan: dark, the chief value
    return ArmMap(values.T.reshape(3, *shape), tuple(det_a), index, degenerate)


# --- the job -------------------------------------------------------------------------------------------------------


def _with_jones(result: FringeResult, norms: Sequence[F64], tables: Mapping[tuple[int, int], C128]) -> FringeResult:
    """Jones at the output of a finished scalar job."""
    start = time.perf_counter()
    arm = tuple(float(n[0]) * part for n, part in zip(norms, result.arm_intensity, strict=True))
    mutual = {pair: complex(tables[pair][0, 0]) * term for pair, term in result.mutual.items()}
    result.seconds["jones"] = result.seconds.get("jones", 0.0) + time.perf_counter() - start
    return replace(result, arm_intensity=arm, mutual=mutual)


def with_output_jones(result: FringeResult, scene: Scene, source: VectorSource) -> FringeResult:
    """A finished scalar job of ``scene`` under another uniform polarization: the last step of the ``"uniform"`` route,
    without running the job again. ``result`` itself stays as it is."""
    if source.y_field is not None or source.jones != "uniform":
        raise ValueError("only the uniform route ends in a multiplication")
    arms = scene.arms_at(scene.detector.id)
    if len(arms) != len(result.arm_intensity):
        raise ValueError(f"{len(arms)} arms in the scene, {len(result.arm_intensity)} in the result")
    sign = 1.0 if source.defect == "mirror_plus" else -1.0
    jones = [arm_jones(scene, arm, source.inserts.get(k, ()), mirror_sign=sign) for k, arm in enumerate(arms)]
    _, norms, tables = arm_tables(jones, source)
    return _with_jones(result, norms, tables)


def run_vector_scene(
    scene: Scene,
    config: JobConfig,
    source: VectorSource = VectorSource(),  # noqa: B008 - frozen
    *,
    literal: LiteralSum | None = None,
) -> FringeResult:
    """Plan and sum one frame through the route ``source`` asks for; ``seconds["total"]`` is the wall clock of it."""
    start = time.perf_counter()
    plan = fj.plan_job(scene, config)
    mark = time.perf_counter()
    jones = plan_jones(plan, source)
    vectors, norms, tables = arm_tables(jones, source)
    fj._timed(plan.seconds, "jones", mark)
    if source.y_field is not None or literal is not None:
        if literal is not None and ("L5" in plan.config.levels or not (plan.is_l0 or plan.band.monochromatic)):
            raise ValueError("LiteralSum runs on L0: the sum needs each wavelength's own field, and L5 holds no τ")
        y_input = None if source.y_field is None else _y_inputs(plan, source)
        terms = _replay_terms(source, vectors, norms, tables, y_input, literal)
        with _patched_terms(terms):
            result = fj.run_job(plan)
    elif source.jones == "emitter":
        mark = time.perf_counter()
        factors = emitter_tilt_factors(plan, jones, source)
        fj._timed(plan.seconds, "jones", mark)
        with _patched_terms(_multiplied_terms(lambda pair, index: complex(factors[pair][index]))):
            result = fj.run_job(plan)
    elif source.jones == "map":
        mark = time.perf_counter()
        maps = [fan_jones_map(plan, k, jones[k], source) for k in range(len(jones))]
        if any(m.degenerate for m in maps):
            plan.warnings["jones_map_degenerate"] = sum(m.degenerate for m in maps)
        norm_maps = [np.sum(m.vector.real**2 + m.vector.imag**2, axis=0) for m in maps]
        pair_maps = {pair: np.sum(maps[pair[0]].vector * maps[pair[1]].vector.conj(), axis=0) for pair in tables}
        fj._timed(plan.seconds, "jones", mark)
        with _patched_terms(_multiplied_terms(lambda pair, index: pair_maps[pair], norm_maps)):
            result = fj.run_job(plan)
    else:
        result = _with_jones(fj.run_job(plan), norms, tables)
    result.seconds["total"] = time.perf_counter() - start
    return result


__all__ = [
    "ARM_STEPS",
    "ArmJones",
    "ArmMap",
    "DEFECTS",
    "FACTOR_ZERO",
    "LiteralSum",
    "MAP_RAYS",
    "VectorField",
    "VectorSource",
    "arm_jones",
    "arm_tables",
    "defining_surface",
    "emitter_tilt_factors",
    "fan_jones_map",
    "half_wave",
    "plan_jones",
    "quarter_wave",
    "run_vector_scene",
    "source_axes",
    "waveplate",
    "with_output_jones",
]
