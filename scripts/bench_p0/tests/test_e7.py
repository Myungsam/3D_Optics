"""Tests of the vector field on the fringe job (lane sheet p0-vector; plan §3.5, §6.7, §6.8, row E7).

Run: ``uv run pytest scripts/bench_p0/tests/test_e7.py -n 1``. Grids are the smallest that still hold the rules, so the
numbers here are bounds on the machinery, not E7's results (``e7_vector.py``). Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import replace

import common
import e7_vector as e7
import numpy as np
import pytest
from proto import fringe_job as fj
from proto import metrics as mt
from proto import vector_field as vf
from proto.bridge import BenchSource, Detector, IdealLens, build_path_system, frame_at, run_arm
from proto.fringe_job import JobConfig
from proto.vector_field import VectorField, VectorSource, half_wave, quarter_wave, waveplate

from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec
from tests.data import bench_scenes as bs

SQ = math.sqrt(0.5)
FAST = JobConfig(field_n=128, det_n=128, m=(9, 3), surface_model="straight")
BROAD = JobConfig(
    field_n=128, det_n=128, m=(9, 3), n_env=2, levels=e7.LEVELS_EXTENT, surface_model="straight", promote=False
)
L5_MONO = replace(FAST, levels=e7.BRUTE_LEVELS | {"L5"})
L5_BROAD = replace(BROAD, levels=BROAD.levels | {"L5"})
Y_AXIS, Z_AXIS, X_AXIS = np.array(bs.Y), np.array(bs.Z), np.array(bs.X)


def _s_s(u: float = 0.5) -> bs.Scene:
    return bs.s_s(bs.d_for_u_um(u, 0.2))


def _s_ts() -> bs.Scene:
    return bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0))


def _v(result, scene) -> float:
    return e7.worst_v(e7.v_numbers(result, scene))


def _mirror(part_id: str, position, normal) -> bs.Part:
    return bs.Part(part_id, "mirror", position, normal, 20.0)


def _paths_scene(source: bs.Source, parts: tuple[bs.Part, ...], *arms: tuple[str, ...]) -> bs.Scene:
    detector = bs.Detector("D", (1000.0, 0.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, 5.0, 64)
    return bs.Scene(
        "chain",
        {},
        parts,
        source,
        (detector,),
        64,
        tuple(bs.Arm("D", (*a, "D"), (*a, "D")) for a in arms),
        (),
    )


# --- signs (preamble: physics conventions) --------------------------------------------------------------------------


def test_converging_lens_focuses_at_plus_100_mm() -> None:
    """D18: a converging f = 100 mm lens focuses at +100 mm. A sign error would leave no focus on this side."""
    source = BenchSource(LaserSource(0.6328, (1.0, 1.0), 0.0, (1.0, 1.0)), frame_at((0, 0, -50), (0, 0, 1), (1, 0, 0)))
    peaks = {}
    for z in (90.0, 100.0, 110.0):
        path = build_path_system(
            [IdealLens((0, 0, 0), (0, 0, 1), 100.0, None), Detector((0, 0, z), (0, 0, -1))],
            source,
        )
        peaks[z] = float(np.max(np.abs(run_arm(path, GridSpec(n=128, preview_n=128, n_max=128)).field.u)))
    assert peaks[100.0] > 2.0 * peaks[90.0]
    assert peaks[100.0] > 2.0 * peaks[110.0]


def test_retarder_lags_as_a_longer_path_does() -> None:
    """A retarder's lag and the same lag as a real path give one fringe phase; the flipped sign does not, with V the
    same. Small, mid and large lag."""
    for delta in (0.1, 0.5 * math.pi, 3.0):
        good = e7.sign_control(delta)
        assert good["phase_plate_rad"] == pytest.approx(good["phase_path_rad"], abs=1e-6)
        assert good["phase_plate_rad"] == pytest.approx(delta, abs=1e-6)
    path = e7.sign_control(0.5 * math.pi)["phase_path_rad"]
    flipped = e7.sign_control(-0.5 * math.pi)["phase_plate_rad"]  # the plate's sign turned, the path as it was
    assert abs(math.remainder(path - flipped, 2.0 * math.pi)) == pytest.approx(math.pi, abs=1e-6)


# --- elements -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("phi_deg", [0.0, 10.0, 22.5, 45.0, 80.0])
@pytest.mark.parametrize("psi_deg", [0.0, 30.0, 90.0])
def test_half_wave_takes_psi_to_two_phi_minus_psi(phi_deg: float, psi_deg: float) -> None:
    """§6.7."""
    psi = math.radians(psi_deg)
    out = half_wave(math.radians(phi_deg)) @ np.array([math.cos(psi), math.sin(psi)])
    target = math.radians(2.0 * phi_deg - psi_deg)
    assert abs(np.vdot(np.array([math.cos(target), math.sin(target)]), out)) == pytest.approx(1.0, abs=1e-12)


def test_quarter_wave_at_45_makes_circular_light_of_opposite_hands() -> None:
    """§6.7: QWP(45°), x input: S₃ = ±1; the −45° plate gives the other hand, and they are orthogonal."""

    def s3(e: np.ndarray) -> float:
        return 2.0 * float((e[0].conj() * e[1]).imag)

    plus = quarter_wave(math.pi / 4.0) @ np.array([1.0, 0.0])
    minus = quarter_wave(-math.pi / 4.0) @ np.array([1.0, 0.0])
    assert abs(s3(plus)) == pytest.approx(1.0, abs=1e-12)
    assert s3(minus) == pytest.approx(-s3(plus), abs=1e-12)
    assert abs(np.vdot(minus, plus)) < 1e-15
    assert abs(plus @ minus) == pytest.approx(1.0, abs=1e-12)  # without the conjugate they look parallel


def test_waveplates_are_unitary() -> None:
    for phi, delta in ((0.3, 0.2), (1.1, math.pi), (-0.7, 2.5)):
        j = waveplate(phi, delta)
        assert np.allclose(j.conj().T @ j, np.eye(2), atol=1e-14)


# --- the chain ------------------------------------------------------------------------------------------------------


def test_one_mirror_is_diag_minus_one_plus_one_in_the_basis() -> None:
    """Plan line 301: ``E′ = −reflect(E)`` is ``diag(−1, +1)`` with x′ = reflect(x), y′ = z′ × x′."""
    scene = bs.e1b_parity(1)
    arm = scene.arms[0]
    j = vf.arm_jones(scene, arm)
    assert j.reflections == 1
    assert np.array_equal(j.local, np.diag([-1.0 + 0.0j, 1.0 + 0.0j]))
    x, y, d = vf.source_axes(scene)
    normal = np.asarray(scene.part(arm.path[0].partition(":")[0]).normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    assert np.allclose(j.basis[0], x - 2.0 * float(x @ normal) * normal, atol=1e-14)
    assert np.allclose(j.basis[1], np.cross(j.direction, j.basis[0]), atol=1e-14)
    assert np.allclose(j.vector((1.0, 0.0)), -j.basis[0], atol=1e-14)
    assert np.allclose(j.vector((0.0, 1.0)), j.basis[1], atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_chain_is_the_conductor_on_one_two_three_mirrors(n: int) -> None:
    scene = bs.e1b_parity(n)
    x, y, _ = vf.source_axes(scene)
    j = vf.arm_jones(scene, scene.arms[0])
    assert np.allclose(j.vector((1.0, 0.0)), e7.conductor_vector(scene, scene.arms[0], x), atol=1e-13)
    assert np.allclose(j.vector((0.0, 1.0)), e7.conductor_vector(scene, scene.arms[0], y), atol=1e-13)
    assert np.allclose(j.chain @ x, j.vector((1.0, 0.0)), atol=1e-13)


def test_plus_reflect_is_caught_on_odd_mirror_counts_only() -> None:
    """A mirror sign bug keeps V and I on balanced arms: only an odd count against the conductor shows it."""
    rows = {row["mirrors"]: row["conductor_max_abs"] for row in e7.parity_rows(mirror_sign=+1.0)}
    assert rows[1] > 1.0 and rows[3] > 1.0
    assert rows[2] < 1e-13
    scene = _s_s()
    out = vf.run_vector_scene(scene, FAST, VectorSource(defect="mirror_plus"))
    assert mt.rel_l2(out.intensity, fj.run_scene(scene, FAST).intensity) < 1e-12


@pytest.mark.parametrize("scene_of", [_s_s, _s_ts], ids=["S-S", "S-TS"])
@pytest.mark.parametrize("model", ["straight", "ray"])
def test_basis_is_the_pipeline_frame(scene_of, model: str) -> None:
    """``geometry/basis.py`` along the scene's normals against the frame the pipeline gives, 2 and 6 reflections."""
    plan = fj.plan_job(scene_of(), JobConfig(field_n=128, det_n=64, m=(3, 3), surface_model=model))
    for k, j in enumerate(vf.plan_jones(plan, VectorSource())):
        frame = np.asarray(plan.centre_arms[k].field.frame.matrix, dtype=np.float64)
        assert np.max(np.abs(frame[:3, 0] - j.basis[0])) <= e7.TOL_BASIS
        assert np.max(np.abs(frame[:3, 1] - j.basis[1])) <= e7.TOL_BASIS
        assert np.max(np.abs(frame[:3, 2] - j.direction)) <= e7.TOL_BASIS


@pytest.mark.parametrize("scene_of", [_s_s, _s_ts], ids=["S-S", "S-TS"])
def test_interferometer_arms_agree_under_x_and_y(scene_of) -> None:
    """Both arms even: the pair table is the identity, S-TS's non-planar detours included (y and z both come back)."""
    scene = scene_of()
    arms = scene.arms_at(scene.detector.id)
    source = VectorSource(jx=1.0, jy=1.0, y_field="same")
    _, _, tables = vf.arm_tables([vf.arm_jones(scene, arm) for arm in arms], source)
    assert np.allclose(tables[(0, 1)], np.eye(2), atol=1e-14)
    a, b = vf.arm_jones(scene, arms[0]), vf.arm_jones(scene, arms[1])
    assert np.allclose(a.vector((1.0, 0.0)), Y_AXIS, atol=1e-14)  # the source's x is bench y, in the MZ's plane
    assert np.allclose(b.vector((0.0, 1.0)), Z_AXIS, atol=1e-14)


def test_periscope_turns_the_polarization_with_no_element() -> None:
    """Numbers worked by hand: a flat fold and a two-mirror periscope to the same direction leave x in along −y and +z,
    orthogonal by geometry alone, and the pair table is a swap."""
    source = bs.Source("laser", (0.0, 0.0, 0.0), bs.Y, bs.X, 0.6328, 1.0)
    parts = (
        _mirror("P1", (0.0, 10.0, 0.0), (0.0, -1.0, 1.0)),
        _mirror("P2", (0.0, 10.0, 10.0), (1.0, 0.0, -1.0)),
        _mirror("F", (0.0, 10.0, 0.0), (1.0, -1.0, 0.0)),
    )
    scene = _paths_scene(source, parts, ("P1:R", "P2:R"), ("F:R",))
    periscope, fold = (vf.arm_jones(scene, arm) for arm in scene.arms)
    assert np.allclose(periscope.direction, X_AXIS, atol=1e-14) and np.allclose(fold.direction, X_AXIS, atol=1e-14)
    assert np.allclose(periscope.vector((1.0, 0.0)), Z_AXIS, atol=1e-14)
    assert np.allclose(fold.vector((1.0, 0.0)), -Y_AXIS, atol=1e-14)
    _, _, tables = vf.arm_tables([periscope, fold], VectorSource(jx=1.0, jy=1.0, y_field="same"))
    assert np.allclose(tables[(0, 1)], [[0.0, 1.0], [1.0, 0.0]], atol=1e-14)


def test_unequal_reflections_flip_the_s_sign_and_plus_reflect_does_not() -> None:
    """Plan line 301: three mirrors against two in one plane: −1 on s, where scalar has +1. The planted ``+reflect``
    leaves V alone and gets this sign wrong."""
    source = bs.Source("laser", (0.0, 0.0, 0.0), bs.X, bs.Y, 0.6328, 1.0)
    parts = (
        _mirror("M1", (10.0, 0.0, 0.0), (-1.0, 1.0, 0.0)),
        _mirror("A2", (10.0, 10.0, 0.0), (1.0, -1.0, 0.0)),
        _mirror("B2", (10.0, 10.0, 0.0), (-1.0, -1.0, 0.0)),
        _mirror("B3", (0.0, 10.0, 0.0), (1.0, 1.0, 0.0)),
    )
    scene = _paths_scene(source, parts, ("M1:R", "A2:R"), ("M1:R", "B2:R", "B3:R"))
    s_state = (0.0, 1.0)  # the source's y is bench z, normal to the plane of every mirror here

    def g(sign: float) -> complex:
        a, b = (vf.arm_jones(scene, arm, mirror_sign=sign) for arm in scene.arms)
        return complex(a.vector(s_state) @ b.vector(s_state).conj())

    assert g(-1.0) == pytest.approx(-1.0, abs=1e-14)
    assert g(+1.0) == pytest.approx(+1.0, abs=1e-14)


def test_insert_on_a_token_the_arm_does_not_have_is_refused() -> None:
    scene = _s_s()
    with pytest.raises(ValueError, match="not on the arm"):
        vf.arm_jones(scene, scene.arms_at("D1")[0], (("M_B:R", half_wave(0.1)),))


def test_insert_acts_in_the_local_basis_behind_its_token() -> None:
    """A plate before an odd number of reflections reads with the opposite hand: QWP(+45°) behind M_A then BS2 equals
    QWP(−45°) at the end. This is why ``e7_vector`` puts both arms' plates behind an even count."""
    scene = _s_s()
    arm = scene.arms_at("D1")[0]
    before = vf.arm_jones(scene, arm, (("M_A:R", quarter_wave(math.pi / 4.0)),))
    after = vf.arm_jones(scene, arm, (("BS2:R", quarter_wave(-math.pi / 4.0)),))
    assert np.allclose(before.local, after.local, atol=1e-14)
    assert np.allclose(before.chain, after.chain, atol=1e-14)


# --- the pair form --------------------------------------------------------------------------------------------------


def test_pair_form_is_the_literal_sum_on_random_fields_and_states() -> None:
    """Plan line 300 against what the job keeps, with complex states and mixing chains; ``no_conj`` is planted."""
    rng = np.random.default_rng(7)
    scene = _s_s()
    arms = scene.arms_at("D1")
    u = rng.normal(size=(2, 16, 16)) + 1j * rng.normal(size=(2, 16, 16))
    for trial in range(5):
        state = rng.normal(size=2) + 1j * rng.normal(size=2)
        state = state / np.linalg.norm(state)
        inserts = {
            0: ((e7.TOKEN_A, waveplate(rng.uniform(-3, 3), rng.uniform(0, 6))),),
            1: ((e7.TOKEN_B, waveplate(rng.uniform(-3, 3), rng.uniform(0, 6))),),
        }
        source = VectorSource(jx=state[0], jy=state[1], inserts=inserts)
        jones = [vf.arm_jones(scene, arm, inserts[k]) for k, arm in enumerate(arms)]
        vectors, norms, tables = vf.arm_tables(jones, source)
        literal = np.sum(np.abs(vectors[0][0][:, None, None] * u[0] + vectors[1][0][:, None, None] * u[1]) ** 2, axis=0)
        pair = norms[0][0] * np.abs(u[0]) ** 2 + norms[1][0] * np.abs(u[1]) ** 2
        pair = pair + 2.0 * (tables[(0, 1)][0, 0] * u[0] * u[1].conj()).real
        assert mt.rel_l2(pair, literal) < 1e-13, trial
        _, _, wrong = vf.arm_tables(jones, replace(source, defect="no_conj"))
        bad = norms[0][0] * np.abs(u[0]) ** 2 + norms[1][0] * np.abs(u[1]) ** 2
        bad = bad + 2.0 * (wrong[(0, 1)][0, 0] * u[0] * u[1].conj()).real
        assert mt.rel_l2(bad, literal) > 1e-3, trial


def test_vector_field_keeps_the_bits_of_x_and_refuses_another_grid() -> None:
    scene = _s_s()
    built = fj.plan_job(scene, FAST).centre_arms[0].field
    u = np.asarray(built.u)
    x_only = u.real.astype(np.float64) ** 2 + u.imag.astype(np.float64) ** 2
    assert np.array_equal(VectorField(built).intensity(), x_only)
    zero = replace(built, u=np.zeros(u.shape, u.dtype))
    assert np.array_equal(VectorField(built, zero).intensity(), x_only)
    assert not np.array_equal(VectorField(built, built).intensity(), x_only)
    with pytest.raises(ValueError, match="differ in dx"):
        VectorField(built, replace(zero, dx=2.0 * built.dx))
    with pytest.raises(ValueError, match="shapes differ"):
        VectorField(built, replace(zero, u=np.zeros((8, 8), u.dtype)))


# --- jobs -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scene_of", "config"),
    [(_s_s, FAST), (_s_ts, BROAD), (_s_s, replace(FAST, surface_model="ray"))],
    ids=["S-S", "S-TS L1", "S-S ray"],
)
@pytest.mark.parametrize("arm_index", [0, 1])
def test_single_arm_x_is_scalar_bits_with_y_none_and_y_zero(scene_of, config: JobConfig, arm_index: int) -> None:
    """AC-42. Scalar against itself first, or the test says nothing; the 0 field really goes through its replays."""
    full = scene_of()
    scene = replace(full, arms=(full.arms_at("D1")[arm_index],))
    scalar = fj.run_scene(scene, config)
    assert np.array_equal(scalar.intensity, fj.run_scene(scene, config).intensity)
    none = vf.run_vector_scene(scene, config)
    zero = vf.run_vector_scene(scene, config, VectorSource(jy=1.0, y_field="zero"))
    assert np.array_equal(scalar.intensity, none.intensity)
    assert np.array_equal(scalar.intensity, zero.intensity)
    assert none.n_replays == scalar.n_replays
    assert zero.n_replays > scalar.n_replays
    assert not np.array_equal(scalar.intensity, np.nextafter(scalar.intensity, np.inf))  # the estimator sees one ulp


def test_literal_form_loses_the_bits_the_job_keeps() -> None:
    """Why the arm term stays apart: ``Σ_c |p_c U|²`` on a rotated input differs in the last bits, and bit equality sees
    what rel L2 cannot."""
    full = _s_s()
    scene = replace(full, arms=(full.arms_at("D1")[0],))
    scalar = fj.run_scene(scene, FAST)
    literal = vf.LiteralSum()
    vf.run_vector_scene(scene, FAST, VectorSource(jx=math.cos(0.5), jy=math.sin(0.5)), literal=literal)
    assert int(np.count_nonzero(literal.images[0] != scalar.intensity)) > 0
    assert mt.rel_l2(literal.images[0], scalar.intensity) < 1e-12


def test_job_keeps_the_bits_under_a_pool() -> None:
    """The components run per emitter on the same pool as the scalar job: results added in a fixed order."""
    scene = _s_s()
    source = VectorSource(jx=SQ, jy=SQ, y_field="theta")
    one = vf.run_vector_scene(scene, replace(FAST, workers=1), source)
    two = vf.run_vector_scene(scene, replace(FAST, workers=2), source)
    assert np.array_equal(one.intensity, two.intensity)


@pytest.mark.parametrize(
    ("scene_of", "config"),
    [(_s_s, FAST), (_s_ts, BROAD)],
    ids=["S-S", "S-TS L1"],
)
def test_two_arms_match_scalar_under_x_y_and_45(scene_of, config: JobConfig) -> None:
    """AC-42's two-arm row; the sign of the pair factor is what this can catch."""
    scene = scene_of()
    scalar = fj.run_scene(scene, config)
    real = vf.run_vector_scene(scene, config)
    assert mt.rel_l2(real.intensity, scalar.intensity) <= e7.LIMIT_TWO_ARM
    for jx, jy in ((1.0, 0.0), (0.0, 1.0), (SQ, SQ)):
        out = vf.with_output_jones(scalar, scene, VectorSource(jx=jx, jy=jy))
        assert mt.rel_l2(out.intensity, scalar.intensity) <= 1e-12
    flipped = {1: ((e7.TOKEN_B, half_wave(math.pi / 2.0)),)}  # ψ → π − ψ: x back on itself with the sign turned
    out = vf.with_output_jones(scalar, scene, VectorSource(inserts=flipped))
    assert mt.rel_l2(out.intensity, scalar.intensity) > e7.LIMIT_TWO_ARM  # the same V, the fringes inverted
    assert e7.v_numbers(out, scene)["v_mutual"] == pytest.approx(e7.v_numbers(scalar, scene)["v_mutual"], rel=1e-12)


@pytest.mark.parametrize("u", [0.0, 0.5, 1.5])
def test_v_follows_cos_delta_psi_and_vanishes_at_90(u: float) -> None:
    """§6.8, half-integer u so the scalar V is not a sinc zero; 89.9° at full V is above the limit, 90° below."""
    scene = _s_s(u)
    scalar = fj.run_scene(scene, FAST)
    base = e7.v_numbers(scalar, scene)["v_mutual"]
    assert base > e7.V_NOT_VACUOUS
    for deg in (0.0, 30.0, 60.0, 85.0, 89.0, 89.9):
        out = vf.with_output_jones(scalar, scene, VectorSource(inserts=e7.hwp_arm_b(deg)))
        ratio = e7.v_numbers(out, scene)["v_mutual"] / base
        assert ratio == pytest.approx(abs(math.cos(math.radians(deg))), rel=e7.LIMIT_COS_REL)
    out = vf.with_output_jones(scalar, scene, VectorSource(inserts=e7.hwp_arm_b(90.0)))
    assert _v(out, scene) <= e7.LIMIT_ORTH_V
    if u == 0.0:
        near = vf.with_output_jones(scalar, scene, VectorSource(inserts=e7.hwp_arm_b(90.0 - e7.ANGLE_OFF_DEG)))
        assert e7.v_numbers(near, scene)["v_mutual"] > e7.LIMIT_ORTH_V


@pytest.mark.parametrize(
    ("defect", "inserts"),
    [("no_pair_factor", e7.hwp_arm_b(90.0)), ("no_conj", e7.CIRCULAR_PAIR)],
)
def test_bugs_that_keep_v_are_caught_by_the_orthogonal_limit(defect: str, inserts) -> None:
    """The planted Jones bugs that leave V at its scalar value on the pair that should give 0."""
    scene = _s_s(0.0)
    good = vf.run_vector_scene(scene, FAST, VectorSource(inserts=inserts))
    bad = vf.run_vector_scene(scene, FAST, VectorSource(inserts=inserts, defect=defect))
    assert _v(good, scene) <= e7.LIMIT_ORTH_V
    assert _v(bad, scene) > 0.5
    assert _v(bad, scene) == pytest.approx(_v(fj.run_scene(scene, FAST), scene), rel=1e-6)


def test_missing_conjugate_does_not_show_on_a_linear_pair() -> None:
    """So a linear orthogonal pair alone would pass this bug; the circular pair is there for that."""
    scene = _s_s(0.0)
    out = vf.run_vector_scene(scene, FAST, VectorSource(inserts=e7.hwp_arm_b(90.0), defect="no_conj"))
    assert _v(out, scene) <= e7.LIMIT_ORTH_V


def test_a_lost_arm_passes_the_v_limit_and_fails_the_power_row() -> None:
    """V = 0 for the wrong reason, which is why ``arm_power_rel_l2`` sits beside the orthogonal V."""
    scene = _s_s(0.0)
    scalar = fj.run_scene(scene, FAST)
    good = vf.run_vector_scene(scene, FAST, VectorSource(inserts=e7.hwp_arm_b(90.0)))
    bad = vf.run_vector_scene(scene, FAST, VectorSource(inserts=e7.hwp_arm_b(90.0), defect="drop_arm"))
    assert _v(bad, scene) <= e7.LIMIT_ORTH_V
    assert mt.rel_l2(good.arm_intensity[1], scalar.arm_intensity[1]) <= e7.TOL_ARM_POWER
    assert mt.rel_l2(bad.arm_intensity[1], scalar.arm_intensity[1]) > e7.TOL_ARM_POWER


def test_each_component_gets_its_replay() -> None:
    """Plan line 298, counted: both arms, both components, every emitter; the centre's x is the build."""
    scene = _s_s()
    scalar = fj.run_scene(scene, FAST)
    source = VectorSource(jx=SQ, jy=SQ, y_field="theta")
    two = vf.run_vector_scene(scene, FAST, source)
    n_e = FAST.m[0] * FAST.m[1]
    assert scalar.n_replays == 2 * n_e - 2
    assert two.n_replays == 2 * 2 * n_e - 2
    doubled = vf.run_vector_scene(scene, FAST, replace(source, defect="double_replay"))
    assert doubled.n_replays == 2 * two.n_replays
    assert np.array_equal(doubled.intensity, two.intensity)  # the planted cost changes nothing but the clock


@pytest.mark.parametrize(("scene_of", "config"), [(_s_s, FAST), (_s_ts, BROAD)], ids=["S-S", "S-TS L1"])
def test_two_replays_of_one_amplitude_are_one_propagation(scene_of, config: JobConfig) -> None:
    """AC-42's 45° row, the pair terms through L1 and L3 too; an arm that mixes x and y needs all four of them."""
    scene = scene_of()
    scalar = fj.run_scene(scene, config)
    both = {"jx": SQ, "jy": SQ}
    same = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same"))
    assert mt.rel_l2(same.intensity, scalar.intensity) <= e7.LIMIT_45
    mix = {1: ((e7.TOKEN_B, half_wave(math.pi / 8.0)),)}
    two = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=mix))
    one = vf.with_output_jones(scalar, scene, VectorSource(**both, inserts=mix))
    assert mt.rel_l2(two.intensity, one.intensity) <= e7.TOL_CROSS
    assert mt.rel_l2(two.intensity, scalar.intensity) > 1e-3  # the mix did something
    orth = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=e7.hwp_arm_b(0.0)))
    assert _v(orth, scene) <= e7.LIMIT_ORTH_V


def test_two_replays_of_two_amplitudes_are_two_scalar_runs() -> None:
    """The y component on its own half angle against a scalar job at that angle; ``y_as_x`` is the planted bug."""
    scene = _s_s(0.0)
    src = scene.source
    scene_y = replace(scene, source=replace(src, theta_rad=0.75 * src.theta_rad))
    expected = 0.5 * (fj.run_scene(scene, FAST).intensity + fj.run_scene(scene_y, FAST).intensity)
    both = {"jx": SQ, "jy": SQ, "y_field": "theta"}
    good = vf.run_vector_scene(scene, FAST, VectorSource(**both))
    bad = vf.run_vector_scene(scene, FAST, VectorSource(**both, defect="y_as_x"))
    assert mt.rel_l2(good.intensity, expected) <= e7.LIMIT_I
    assert mt.rel_l2(bad.intensity, expected) > e7.LIMIT_I


@pytest.mark.parametrize(
    "source",
    [
        VectorSource(inserts=e7.hwp_arm_b(30.0)),
        VectorSource(inserts=e7.hwp_arm_b(90.0)),
        VectorSource(inserts=e7.CIRCULAR_PAIR),
        VectorSource(jx=SQ, jy=SQ, y_field="theta"),
        VectorSource(jx=SQ, jy=SQ, y_field="same", inserts={1: ((e7.TOKEN_B, half_wave(math.pi / 8.0)),)}),
    ],
    ids=["30 deg", "90 deg", "circular", "theta", "mix"],
)
def test_literal_sum_matches_the_pair_form_and_gives_v_from_intensities(source: VectorSource) -> None:
    """Plan line 300 written out, per emitter; V by four arm phases from intensities alone against ``mutual``."""
    scene = _s_s()
    literal = vf.LiteralSum()
    result = vf.run_vector_scene(scene, FAST, source, literal=literal)
    assert mt.rel_l2(literal.images[0], result.intensity) <= e7.TOL_LITERAL
    four = mt.four_step(*literal.images)
    lit = four.mean >= 0.1 * float(four.mean.max())
    v_map = mt.v_map_from_mutual(result.mutual[(0, 1)], *result.arm_intensity)
    assert float(np.max(np.abs(four.v - v_map)[lit])) <= e7.TOL_LITERAL


def test_literal_sum_adds_up_when_the_job_runs_on_a_pool() -> None:
    """The emitters run on the job's pool: every thread's first add and every ``+=`` must count."""
    field = np.ones((3, 256, 256), np.complex128)
    expected = np.full((256, 256), 3.0 * 4.0)  # three components of |1|², four threads
    for _ in range(50):
        literal = vf.LiteralSum()
        start = threading.Barrier(4)

        def add(literal: vf.LiteralSum = literal, start: threading.Barrier = start) -> None:
            start.wait()
            literal.add(1.0, [field])

        threads = [threading.Thread(target=add) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert np.array_equal(literal.images[0], expected)


def test_literal_sum_refuses_the_envelope_levels() -> None:
    with pytest.raises(ValueError, match="L0"):
        vf.run_vector_scene(_s_ts(), BROAD, VectorSource(), literal=vf.LiteralSum())
    with pytest.raises(ValueError, match="L5"):
        vf.run_vector_scene(_s_s(), L5_MONO, VectorSource(), literal=vf.LiteralSum())


@pytest.mark.parametrize(("scene_of", "config"), [(_s_s, L5_MONO), (_s_ts, L5_BROAD)], ids=["S-S", "S-TS L1"])
def test_routes_follow_the_job_on_l5(scene_of, config: JobConfig) -> None:
    """A final combination may take L5 (p0-samples): the job keeps its bits under one propagation, and two replays are
    the same sums with no per-emitter replay. Both against the L5 scalar job, which ``e2_samples --l5`` holds against
    brute force, and a real run that the L5 terms are reached."""
    scene = scene_of()
    scalar = fj.run_scene(scene, config)
    assert scalar.n_replays == 0
    one = vf.run_vector_scene(scene, config)
    for a, b in zip(one.arm_intensity, scalar.arm_intensity, strict=True):
        assert np.array_equal(a, b)
    assert mt.rel_l2(one.intensity, scalar.intensity) <= 1e-12
    both = {"jx": SQ, "jy": SQ}
    same = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same"))
    assert same.n_replays == 0
    assert mt.rel_l2(same.intensity, scalar.intensity) <= e7.LIMIT_45
    orth = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=e7.hwp_arm_b(0.0)))
    assert _v(orth, scene) <= e7.LIMIT_ORTH_V
    emitter = vf.run_vector_scene(scene, config, VectorSource(jones="emitter"))
    assert mt.rel_l2(emitter.intensity, scalar.intensity) <= 1e-12


def test_two_amplitudes_on_l5_are_two_scalar_runs() -> None:
    """The y component's own envelope, shifted as x's: against a scalar L5 job at y's half angle."""
    scene = _s_s(0.0)
    src = scene.source
    scene_y = replace(scene, source=replace(src, theta_rad=0.75 * src.theta_rad))
    expected = 0.5 * (fj.run_scene(scene, L5_MONO).intensity + fj.run_scene(scene_y, L5_MONO).intensity)
    both = {"jx": SQ, "jy": SQ, "y_field": "theta"}
    good = vf.run_vector_scene(scene, L5_MONO, VectorSource(**both))
    bad = vf.run_vector_scene(scene, L5_MONO, VectorSource(**both, defect="y_as_x"))
    assert mt.rel_l2(good.intensity, expected) <= e7.LIMIT_I
    assert mt.rel_l2(bad.intensity, expected) > e7.LIMIT_I


@pytest.mark.parametrize("far", [False, True])
def test_emitter_tilt_gives_the_mean_of_alpha_squared(far: bool) -> None:
    """What the chief value leaves out on the orthogonal pair: a small true number, small and large emitter."""
    row = e7.tilt_row(far)
    assert row["v_mutual"] <= e7.LIMIT_ORTH_V
    assert row["v_mutual"] > 0.0
    assert row["rel_dev"] <= e7.TOL_TILT_REL


def test_emitter_route_changes_nothing_without_an_insert() -> None:
    """Both arms even: each emitter's factor is 1, tilted or not."""
    scene = _s_s()
    scalar = fj.run_scene(scene, FAST)
    out = vf.run_vector_scene(scene, FAST, VectorSource(jones="emitter"))
    assert mt.rel_l2(out.intensity, scalar.intensity) <= 1e-12


def test_jones_map_route_agrees_with_the_chief_on_a_uniform_scene() -> None:
    """A real 64² fan on flat mirrors and an ideal collimator gives a constant map; the route lands on the same I."""
    scene = _s_s()
    scalar = fj.run_scene(scene, FAST)
    out = vf.run_vector_scene(scene, FAST, VectorSource(jones="map"))
    assert mt.rel_l2(out.intensity, scalar.intensity) <= 1e-9
    assert not out.warnings.get("jones_map_degenerate")
    plan = fj.plan_job(scene, FAST)
    source = VectorSource()
    jones = vf.plan_jones(plan, source)
    for k, j in enumerate(jones):
        m = vf.fan_jones_map(plan, k, j, source)
        assert not m.degenerate
        assert m.det_a[-1] == pytest.approx(max(m.det_a), rel=1e-6)  # a collimated beam keeps its section
        assert float(np.max(np.abs(m.vector - j.vector((1.0, 0.0))[:, None, None]))) <= 1e-9


def test_jones_map_refuses_inserts() -> None:
    with pytest.raises(ValueError, match="refuses inserts"):
        vf.run_vector_scene(_s_s(), FAST, VectorSource(jones="map", inserts=e7.hwp_arm_b(30.0)))


def test_defining_surface_is_plan_line_299() -> None:
    """Below, at and above the 1e-3 threshold, small and large path."""
    assert vf.defining_surface([0.0, 1e4, 1e4, 1e4]) == (3, False)
    assert vf.defining_surface([0.0, 1e4, 1e4, 9.99]) == (2, True)
    assert vf.defining_surface([0.0, 1e4, 1e4, 10.0]) == (3, False)
    assert vf.defining_surface([1.0]) == (0, False)
    assert vf.defining_surface([1e4, 1.0, 1e4, 1.0, 1.0]) == (2, True)


def test_a_failure_inside_the_job_restores_the_scalar_terms() -> None:
    original = fj._emitter_terms

    def boom(*_args):
        raise RuntimeError("planted")

    with pytest.raises(RuntimeError, match="planted"), vf._patched_terms(boom):
        fj._emitter_terms()
    assert fj._emitter_terms is original


def test_unknown_words_are_refused() -> None:
    with pytest.raises(ValueError, match="y_field"):
        VectorSource(y_field="both")
    with pytest.raises(ValueError, match="jones route"):
        VectorSource(jones="pixel")
    with pytest.raises(ValueError, match="defect"):
        VectorSource(defect="planted")
    with pytest.raises(ValueError, match="chief value"):
        VectorSource(y_field="same", jones="map")
    with pytest.raises(ValueError, match="uniform route"):
        vf.with_output_jones(None, _s_s(), VectorSource(jones="map"))


# --- the other port -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scene_of", "counts"),
    [(_s_s, [1, 3]), (_s_ts, [5, 7])],
    ids=["S-S", "S-TS"],
)
def test_other_port_has_odd_arms_on_the_pipeline_frame(scene_of, counts: list[int]) -> None:
    """D2: every arm odd, the frame's handedness the pipeline's, and the pair still +1: the difference is even."""
    scene = e7.other_port(scene_of())
    plan = fj.plan_job(scene, JobConfig(field_n=128, det_n=64, m=(3, 3), surface_model="straight"))
    jones = vf.plan_jones(plan, VectorSource())
    assert [j.reflections for j in jones] == counts
    for k, j in enumerate(jones):
        frame = np.asarray(plan.centre_arms[k].field.frame.matrix, dtype=np.float64)
        assert np.max(np.abs(frame[:3, 0] - j.basis[0])) <= e7.TOL_BASIS
        assert np.max(np.abs(frame[:3, 1] - j.basis[1])) <= e7.TOL_BASIS
    _, _, tables = vf.arm_tables(jones, VectorSource(jx=1.0, jy=1.0, y_field="same"))
    assert np.allclose(tables[(0, 1)], np.eye(2), atol=1e-14)


def test_single_odd_arm_keeps_the_bits() -> None:
    """``diag(−1, +1)`` to an odd power: the x component is −1 and its norm exactly 1.0."""
    full = e7.other_port(_s_s())
    arm = full.arms_at("D2")[0]
    scene = replace(full, arms=(arm,))
    assert vf.arm_jones(scene, arm).local[0, 0] == -1.0
    assert np.array_equal(fj.run_scene(scene, FAST).intensity, vf.run_vector_scene(scene, FAST).intensity)


def test_the_two_ports_cancel_in_power_and_share_v() -> None:
    """A lossless splitter: what D1's fringes gain D2's lose, under every polarization."""
    row = e7.port_row("S-S", 1)
    for numbers in row["states"].values():
        assert numbers["power_balance"] <= e7.TOL_BALANCE
        assert numbers["d2_rel_l2_to_scalar"] <= e7.LIMIT_TWO_ARM
        assert numbers["v_d2"] == pytest.approx(numbers["v_d1"], rel=1e-3)
    assert row["real_rerun_i_rel_l2"] <= e7.LIMIT_TWO_ARM


def test_four_real_mirror_steps_read_the_scalar_v_and_nothing_on_the_orthogonal_pair() -> None:
    """The intensity-only estimator of §6.2 sees V where there is one, or its 0 on the orthogonal pair means nothing."""
    d_um = bs.d_for_u_um(0.5, 0.2)
    at = lambda k: bs.s_s(d_um + k * bs.LED_UM / 4.0)  # noqa: E731
    expected = e7.v_numbers(fj.run_scene(at(0.0), FAST), at(0.0))["v_mutual"]
    assert e7.four_real_steps(at, FAST, None) == pytest.approx(expected, rel=0.02)
    assert e7.four_real_steps(at, FAST, VectorSource(inserts=e7.hwp_arm_b(90.0))) <= e7.LIMIT_ORTH_V


def test_four_steps_must_be_centred_on_the_coherence_slope() -> None:
    """S-TS at OPD 4 µm sits on the envelope's slope: steps from the frame onward read V 0.2 µm away and pass the
    tolerance, the same steps centred on the frame do not. The first half is the bias, kept as a planted defect."""
    dt_mm = bs.delta_t_for_opd_mm(4.0, 133.0)
    step_mm = bs.LED_UM / 8.0 * 1e-3
    centred = lambda k: bs.s_ts(133.0, dt_mm + k * step_mm)  # noqa: E731
    onward = lambda k: bs.s_ts(133.0, dt_mm + (k + 1.5) * step_mm)  # noqa: E731
    expected = e7.v_numbers(fj.run_scene(centred(0.0), BROAD), centred(0.0))["v_mutual"]
    tolerance = 0.02 * max(expected, 0.2)
    assert abs(e7.four_real_steps(centred, BROAD, None) - expected) <= tolerance
    assert abs(e7.four_real_steps(onward, BROAD, None) - expected) > tolerance


def test_rule_y_row_reads_both_components() -> None:
    row = e7.rule_y_row("S-S", 2)
    assert row["w_y_mm"] < row["w_x_mm"]  # the planted y amplitude really is narrower at the detector
    assert len(row["m_x"]) == len(row["m_y"]) == 2


# --- reading the clock ----------------------------------------------------------------------------------------------


def _stats(one_ms: list[float], base_ms: list[float]) -> dict[str, float]:
    one, base = np.array(one_ms), np.array(base_ms)
    out = {}
    for clock in ("wall", "cpu"):
        out[f"{clock}_median_ratio"] = float(np.median(one) / np.median(base))
        out[f"{clock}_max_ratio"] = float(one.max() / base.max())
    return out


def test_ratio_reads_the_worse_of_median_and_max() -> None:
    stats = _stats([100.0, 110.0, 300.0], [100.0, 100.0, 100.0])
    value, note = e7.ratio_of(stats, True)
    assert value == pytest.approx(3.0)
    assert "벽시계" in note
    stats = _stats([250.0, 250.0, 250.0], [100.0, 100.0, 300.0])
    assert e7.ratio_of(stats, False)[0] == pytest.approx(2.5)


def test_clock_limits_can_fail() -> None:
    """A criterion and a control fed planted numbers, over and under each limit."""

    def timing(one: float, two: float, double: float) -> dict[str, object]:
        def stats(r: float) -> dict[str, object]:
            return {**_stats([r * 1e3], [1e3]), "wall_ms": [r * 1e3], "cpu_ms": [r * 1e3]}

        routes = {"scalar": stats(1.0), "one": stats(one), "two": stats(two), "double": stats(double)}
        case = {"scene": "S-S", "label": "x", "rounds": 1, "routes": routes, "grids": "planted"}
        return {"official": True, "cases": [case], "extras": [case]}

    good = e7.timing_criteria(timing(1.1, 2.0, 3.0))
    assert all(c.passed for c in good)
    bad = {c.name: c.passed for c in e7.timing_criteria(timing(1.3, 2.3, 3.0))}
    assert not bad["전파 1회 + Jones / 스칼라"]
    assert not bad["2 replay / 스칼라"]
    corner = timing(1.1, 2.0, 3.0)
    corner["cases"][0]["corner"] = True
    corner["cases"][0]["routes"]["two"]["wall_ms"] = [1e6]
    assert all(c.passed for c in e7.timing_criteria(corner))  # a corner's time is not a job anyone finishes on
    controls = e7.timing_controls(timing(1.1, 2.0, 3.0))
    assert len(controls) == 2 and all(row["ok"] for row in controls)
    assert not any(row["ok"] for row in e7.timing_controls(timing(1.0, 1.1, 2.1)))


def test_official_run_refuses_a_case_with_no_e2_final(monkeypatch, tmp_path) -> None:
    """The rule-chosen grids are for a provisional run: the drain must measure on what E2 settled, or not at all."""
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    case = e7.scene_cases("S-S")[0]
    assert e7.case_config("S-S", case)[1] == "규칙 격자 (E2 미보고)"
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    with pytest.raises(SystemExit, match="no E2 final"):
        e7.case_config("S-S", case)


def test_clock_takes_each_scenes_slowest_final(monkeypatch, tmp_path) -> None:
    """L5 on one frame moves which job is the largest; the clock must follow it, or the worst case reads low."""
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    assert e7.clock_table() == e7.GATED_CASES

    def write(walls: list[float]) -> None:
        cases = [{"label": str(i), "wall_s": wall} for i, wall in enumerate(walls)]
        text = json.dumps({"params": {"cases": cases}})
        (tmp_path / f"{e7.exp_name('S-S')}.json").write_text(text, encoding="utf-8")

    write([0.9, 1.9, 3.3, 5.0, 66.6, 153.9, 225.4, 249.3, 38.1])
    assert e7.clock_table()["S-S"] == (0, 3, 5, 7, 8)
    assert e7.clock_table()["S-TS"] == e7.GATED_CASES["S-TS"]
    write([0.9, 1.9, 3.3, 5.0, 66.6, 153.9, 225.4, 54.4, 38.1])  # L5 on d = 1616.5 too
    assert e7.clock_table()["S-S"] == (0, 3, 5, 6, 8)
    write([0.9, 1.9, 3.3, 5.0, 66.6, 153.9, 100.0, 54.4, 38.1])  # the slowest is in the table already
    assert e7.clock_table()["S-S"] == e7.GATED_CASES["S-S"]


def test_official_run_refuses_accuracy_kept_from_rule_grids(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    good = {"scene": "S-S", "label": "a", "grids": "E2 최종 조합 (커밋 abc)"}
    bad = {"scene": "S-TS", "label": "b", "grids": "규칙 격자 (E2 미보고)"}
    assert e7.accuracy_on_rule_grids({"v_cases": [good], "two_replay": [good]}) == []
    assert e7.accuracy_on_rule_grids({"v_cases": [good], "two_replay": [bad]}) == ["S-TS b"]
    accuracy = {"v_cases": [good, bad], "two_replay": []}
    (tmp_path / f"{e7.EXP}.json").write_text(
        json.dumps({"params": {"accuracy": accuracy, "controls": []}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="refuses accuracy measured on rule grids"):
        e7.main(["--timing"])


def test_clock_alone_refuses_to_start_without_accuracy(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="no accuracy part"):
        e7.main(["--timing"])
    assert common.read_result(e7.EXP) is None
