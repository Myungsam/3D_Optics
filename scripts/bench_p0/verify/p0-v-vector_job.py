"""p0-v-vector: the fringe job's vector layer against the reference (E7, plan §3.5, §6.8, AC-42), on small grids.

Thing under test: ``proto/vector_field.py`` through ``fringe_job``. Reference: ``p0-v-vector_ref.py``, which imports
nothing from ``scripts/bench_p0``. Never official. Each section is a subcommand and prints JSON::

    uv run python scripts/bench_p0/verify/p0-v-vector_job.py chain     # chains against E' = -reflect(E), random inserts
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py ss        # S-S near frames, E2's final combination
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py odd       # odd difference of reflections in a job
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py cross     # non-unitary insert on two replays
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py scale     # y wider or narrower than x
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py map       # the Jones map on a non-uniform arm
    uv run python scripts/bench_p0/verify/p0-v-vector_job.py lensframe # a lens that turns the chief, then a mirror
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource, half_wave, quarter_wave, waveplate  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_ref", Path(__file__).with_name("p0-v-vector_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["v_ref"] = ref
_spec.loader.exec_module(ref)

SQ = math.sqrt(0.5)
FINAL_NEAR = JobConfig(field_n=128, det_n=256, surface_model="straight")  # E2.S-S final of the near frames


def show(obj) -> None:
    print(
        json.dumps(obj, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    )


# --- chain: ArmJones against E' = -reflect(E), carried by this file's own loop ---------------------------------------


def my_chain(scene: bs.Scene, arm: bs.Arm, inserts, state, metal_sign: float = -1.0) -> np.ndarray:
    """Bench vector at the end of the arm: conductor at each R token, a J on the carried (e_x, e_y) behind a token."""
    d = np.asarray(scene.source.direction, dtype=float)
    ex = np.asarray(scene.source.x_axis, dtype=float)
    ey = np.cross(d, ex)
    e = state[0] * ex + state[1] * ey
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            n = ref.unit(scene.part(part_id).normal)
            e = metal_sign * (e - 2.0 * (e @ n) * n)
            d = ref.reflect(d, n)
            ex = ref.reflect(ex, n)
            ey = np.cross(d, ex)
        for at, j in inserts:
            if at == token:
                p = np.asarray(j) @ np.array([ex @ e, ey @ e])
                e = p[0] * ex + p[1] * ey + (d @ e) * d
    return e


def random_scene(rng: np.random.Generator, n_mirrors: int) -> tuple[bs.Scene, bs.Arm]:
    parts = tuple(
        bs.Part(f"M{i}", "mirror", (float(i), 0.0, 0.0), tuple(ref.unit(rng.normal(size=3))), 10.0)
        for i in range(n_mirrors)
    )
    source = bs.Source("led", (-1.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, emitter_mm=(0.0, 0.0), theta_rad=0.02)
    detector = bs.Detector("D", (1000.0, 0.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, 5.0, 64)
    arm = bs.Arm("D", (), (*(f"M{i}:R" for i in range(n_mirrors)), "D"))
    return bs.Scene("rand", {}, parts, source, (detector,), 64, (arm,), ()), arm


def check_chain() -> dict:
    rng = np.random.default_rng(7)
    worst = {"vector": 0.0, "chain_matrix": 0.0, "norm": 0.0}
    n_trials = 0
    for n_mirrors in (1, 2, 3, 4, 5, 6, 7, 13):
        for _ in range(40):
            scene, arm = random_scene(rng, n_mirrors)
            inserts = []
            for _ in range(rng.integers(0, 3)):
                token = arm.path[rng.integers(0, n_mirrors)]
                inserts.append((token, waveplate(rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi))))
            j = vf.arm_jones(scene, arm, inserts)
            x, y, _ = vf.source_axes(scene)
            for state in ((1, 0), (0, 1), (SQ, SQ), (SQ, 1j * SQ), (0.6, 0.8 * np.exp(0.7j))):
                st = np.asarray(state, dtype=complex)
                mine = my_chain(scene, arm, inserts, st)
                worst["vector"] = max(worst["vector"], float(np.max(np.abs(j.vector(st) - mine))))
                worst["chain_matrix"] = max(
                    worst["chain_matrix"], float(np.max(np.abs(j.chain @ (st[0] * x + st[1] * y) - mine)))
                )
                worst["norm"] = max(worst["norm"], abs(j.norm(st) - float(np.vdot(mine, mine).real)))
                n_trials += 1
    # planted: the reference with the metal sign turned must not match
    scene, arm = random_scene(rng, 3)
    st = np.array([SQ, SQ], dtype=complex)
    planted = float(np.max(np.abs(vf.arm_jones(scene, arm).vector(st) - my_chain(scene, arm, [], st, metal_sign=+1.0))))
    # pair factors of the row's scenes against my chains
    tables = {}
    for name, scene in (("S-S D1", bs.s_s(132.5)), ("S-TS D1", bs.s_ts(133.0, 0.0645))):
        arms = scene.arms_at(scene.detector.id)
        for label, state in (("x", (1, 0)), ("y", (0, 1)), ("45", (SQ, SQ))):
            st = np.asarray(state, dtype=complex)
            ea, eb = my_chain(scene, arms[0], [], st), my_chain(scene, arms[1], [], st)
            ja, jb = vf.arm_jones(scene, arms[0]), vf.arm_jones(scene, arms[1])
            tables[f"{name} {label}"] = {
                "mine": complex(np.vdot(eb, ea)).real,
                "theirs": complex(np.vdot(jb.vector(st), ja.vector(st))).real,
                "E_a_mine": np.real(ea).round(12).tolist(),
            }
    return {"trials": n_trials, "worst": worst, "planted_metal_plus": planted, "tables": tables}


# --- S-S near frames at E2's final combination, against the dense emitter sum ----------------------------------------


def run_ss_frame(d_um: float, config: JobConfig, sc_kw: dict | None = None) -> dict:
    scene = bs.s_s(d_um)
    scalar = fj.run_scene(scene, config)
    u_axis, v_axis = scalar.det.axes_xy()
    step = max(1, scalar.det.nx // 64)
    sc = ref.SSScene(d=d_um * 1e-3, **(sc_kw or {}))
    mom = ref.ss_maps_on(sc, u_axis[::step], v_axis[::step], 200, 20)
    ia_job, ib_job, m_job = (
        scalar.arm_intensity[0][::step, ::step],
        scalar.arm_intensity[1][::step, ::step],
        scalar.mutual[(0, 1)][::step, ::step],
    )
    scale = float(np.sum(ia_job * mom["ia"]) / np.sum(mom["ia"] ** 2))
    i_ref = scale * (mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))
    i_job = scalar.intensity[::step, ::step]
    row = {
        "d_um": d_um,
        "m": list(scalar.m),
        "scale": scale,
        "arm_a_rel_l2": mt.rel_l2(ia_job, scale * mom["ia"]),
        "arm_b_rel_l2": mt.rel_l2(ib_job, scale * mom["ib"]),
        "mutual_complex_rel_l2": mt.rel_l2(m_job, scale * mom["m"]) if np.linalg.norm(mom["m"]) > 0 else None,
        "I_rel_l2": mt.rel_l2(i_job, i_ref),
        "V_mutual_job": mt.v_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity),
        "V_mutual_ref": mt.v_mutual(mom["m"], mom["ia"], mom["ib"]),
        "sweep": [],
    }
    arms = scene.arms_at(scene.detector.id)
    real = vf.run_vector_scene(scene, config)
    row["real_rerun_bits"] = bool(np.array_equal(real.intensity, scalar.intensity))
    for deg in (0.0, 30.0, 60.0, 89.0, 89.9, 90.0):
        inserts = {1: (("BS2:T", half_wave(math.radians(deg) / 2.0)),)}
        out = vf.with_output_jones(scalar, scene, VectorSource(inserts=inserts))
        st = np.array([1.0, 0.0], dtype=complex)
        ea = my_chain(scene, arms[0], [], st)
        eb = my_chain(scene, arms[1], inserts[1], st)
        ov = complex(np.vdot(eb, ea))
        i_vec_ref = scale * (mom["ia"] + mom["ib"] + 2.0 * np.real(ov * mom["m"]))
        v_job = mt.v_mutual(out.mutual[(0, 1)], *out.arm_intensity)
        row["sweep"].append(
            {
                "deg": deg,
                "my_overlap": ov.real,
                "cos": math.cos(math.radians(deg)),
                "V_job": v_job,
                "V_ref": abs(ov) * mt.v_mutual(mom["m"], mom["ia"], mom["ib"]),
                "I_vec_rel_l2": mt.rel_l2(out.intensity[::step, ::step], i_vec_ref),
            }
        )
    return row


def check_ss() -> dict:
    rows = []
    with common.cpu_slots(1):
        for d_um in (0.0, 132.5, 397.5, 1457.5):
            rows.append(run_ss_frame(d_um, FINAL_NEAR))
    # planted: a wrong sign on the job's arm phase must trip the complex comparison
    scalar = fj.run_scene(bs.s_s(132.5), replace(FINAL_NEAR, det_n=64))
    u_axis, v_axis = scalar.det.axes_xy()
    mom = ref.ss_maps_on(ref.SSScene(d=0.1325), u_axis, v_axis, 200, 20)
    scale = float(np.sum(scalar.arm_intensity[0] * mom["ia"]) / np.sum(mom["ia"] ** 2))
    good = mt.rel_l2(scalar.mutual[(0, 1)], scale * mom["m"])
    swapped = mt.rel_l2(np.conj(scalar.mutual[(0, 1)]), scale * mom["m"])
    return {"rows": rows, "planted_arm_order": {"good": good, "conjugated": swapped}}


# --- odd difference of reflections in a job ---------------------------------------------------------------------------


def odd_scene(*, n_det: int = 128, half: float = 8.0, emitter=(0.0, 0.0), field_n: int = 128) -> bs.Scene:
    """S-MZ with arm B's single 90° fold replaced by two 45° folds: (2, 3) reflections at D1, (1, 4) at D2. Both arms
    still end along +x (D1) and +y (D2). B is shorter by 10·(2 − √2) mm, a phase known from the geometry."""
    n = ref.unit((1.0, -1.0, 0.0))
    g = ref.unit((1.0, 1.0, 0.0))
    f1 = ref.unit(np.array([0.0, 1.0, 0.0]) - g)
    f2 = ref.unit(g - np.array([1.0, 0.0, 0.0]))
    parts = (
        bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
        bs.Part("BS1", "splitter", (0.0, 0.0, 0.0), tuple(n), 19.0, {"R": 0.5}),
        bs.Part("M_A", "mirror", (100.0, 0.0, 0.0), tuple(-n), 19.0),
        bs.Part("F1", "mirror", (0.0, 90.0, 0.0), tuple(f1), 19.0),
        bs.Part("F2", "mirror", (10.0, 100.0, 0.0), tuple(f2), 19.0),
        bs.Part("BS2", "splitter", (100.0, 100.0, 0.0), tuple(n), 19.0, {"R": 0.5}),
    )
    source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=emitter, theta_rad=0.02)
    dets = (
        bs.Detector("D1", (150.0, 100.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, half, n_det),
        bs.Detector("D2", (100.0, 150.0, 0.0), (0.0, -1.0, 0.0), bs.X, half, n_det),
    )
    a = ("COL:P", "BS1:T", "M_A:R")
    b = ("COL:P", "BS1:R", "F1:R", "F2:R")
    arms = (
        bs._arm(*a, "BS2:R", "D1"),
        bs._arm(*b, "BS2:T", "D1"),
        bs._arm(*a, "BS2:T", "D2"),
        bs._arm(*b, "BS2:R", "D2"),
    )
    return bs.Scene("ODD", {}, parts, source, dets, field_n, arms, ("mutual",))


def odd_ref(result, l_a: float, l_b: float, lam: float = 0.53e-3, w: float = 2.0) -> dict:
    """Straight Gaussians on the arm's own path length: both on axis, so a flip of the image changes nothing."""
    u_axis, v_axis = result.det.axes_xy()
    xx, yy = np.meshgrid(u_axis, v_axis)
    r2 = xx**2 + yy**2
    k = 2 * np.pi / lam
    zr = np.pi * w**2 / lam

    def beam(length: float) -> np.ndarray:
        q = length + 1j * zr
        return (1j * zr / q) * np.exp(-1j * k * r2 / (2 * q)) * np.exp(-1j * k * length)

    return {"ua": beam(l_a), "ub": beam(l_b)}


def check_odd() -> dict:
    out: dict = {}
    states = {"x (p)": (1.0, 0.0), "y (s)": (0.0, 1.0), "45°": (SQ, SQ)}
    with common.cpu_slots(1):
        scene_d1 = odd_scene()
        scene_d2 = replace(scene_d1, detectors=(scene_d1.detectors[1], scene_d1.detectors[0]))
        for model in ("straight", "ray"):
            config = JobConfig(field_n=128, det_n=128, surface_model=model)
            scalar = fj.run_scene(scene_d1, config)
            l_a, l_b = 300.0, 50.0 + 90.0 + 10.0 * math.sqrt(2.0) + 90.0 + 50.0
            beams = odd_ref(scalar, l_a, l_b)
            amp2 = 0.25  # |r t|² of each arm
            scale = float(np.sum(scalar.arm_intensity[0] * np.abs(beams["ua"]) ** 2) / np.sum(np.abs(beams["ua"]) ** 4))
            m_ref = beams["ua"] * np.conj(beams["ub"])
            rows = {
                "model": model,
                "arms_found": scalar.arm_intensity[0].shape,
                "scale_over_0.25": scale / amp2,
                "scalar_mutual_rel_l2": mt.rel_l2(scalar.mutual[(0, 1)], scale * m_ref),
                "states": {},
            }
            arms = scene_d1.arms_at("D1")
            arms2 = scene_d2.arms_at("D2")
            rows["reflections"] = [vf.arm_jones(scene_d1, a).reflections for a in arms]
            rows["reflections_d2"] = [vf.arm_jones(scene_d2, a).reflections for a in arms2]
            for title, state in states.items():
                st = np.asarray(state, dtype=complex)
                ea, eb = my_chain(scene_d1, arms[0], [], st), my_chain(scene_d1, arms[1], [], st)
                ov = complex(np.vdot(eb, ea))
                source = VectorSource(jx=state[0], jy=state[1])
                real = vf.run_vector_scene(scene_d1, config, source)
                i_ref = scale * (np.abs(beams["ua"]) ** 2 + np.abs(beams["ub"]) ** 2 + 2 * np.real(ov * m_ref))
                ea2, eb2 = my_chain(scene_d2, arms2[0], [], st), my_chain(scene_d2, arms2[1], [], st)
                ov2 = complex(np.vdot(eb2, ea2))
                real_d2 = vf.run_vector_scene(scene_d2, config, source)
                total_d1 = float(np.sum(real.intensity))
                total_d2 = float(np.sum(real_d2.intensity))
                rows["states"][title] = {
                    "my_overlap_D1": ov.real,
                    "their_V_D1": mt.v_mutual(real.mutual[(0, 1)], *real.arm_intensity),
                    "scalar_V_D1": mt.v_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity),
                    "I_rel_l2_to_ref": mt.rel_l2(real.intensity, i_ref) if np.linalg.norm(i_ref) > 0 else None,
                    "I_rel_l2_to_scalar": mt.rel_l2(real.intensity, scalar.intensity),
                    "my_overlap_D2": ov2.real,
                    "P_D1_over_P_arms": total_d1 / float(np.sum(real.arm_intensity[0]) + np.sum(real.arm_intensity[1])),
                    "P_D2_over_P_arms": total_d2
                    / float(np.sum(real_d2.arm_intensity[0]) + np.sum(real_d2.arm_intensity[1])),
                    "energy_D1_plus_D2_over_input": (total_d1 + total_d2)
                    / float(2 * (np.sum(real.arm_intensity[0]) + np.sum(real.arm_intensity[1]))),
                }
            out[model] = rows
        # literal sum on the odd job, 45°: does the 3-D sum agree with the pair form where V goes to 0?
        config = JobConfig(field_n=128, det_n=128, surface_model="straight")
        literal = vf.LiteralSum()
        pair = vf.run_vector_scene(scene_d1, config, VectorSource(jx=SQ, jy=SQ), literal=literal)
        out["literal_45"] = {
            "I_rel_l2": mt.rel_l2(literal.images[0], pair.intensity),
            "v_max_from_intensities": float(np.max(mt.four_step(*literal.images).v)),
        }
    return out


# --- a non-unitary insert on two replays: the within-arm cross term ---------------------------------------------------


def polarizer(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c * c, c * s], [c * s, s * s]], dtype=complex)


def check_cross() -> dict:
    scene = bs.s_s(132.5)
    config = JobConfig(field_n=128, det_n=128, m=(9, 3), surface_model="straight")
    both = {"jx": SQ, "jy": SQ}
    out: dict = {}
    pol45 = polarizer(math.pi / 4.0)
    inserts = {0: (("BS2:R", pol45),), 1: (("BS2:T", pol45),)}
    one = vf.run_vector_scene(scene, config, VectorSource(**both, inserts=inserts))
    literal = vf.LiteralSum()
    two = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=inserts), literal=literal)
    out["polarizer 45 on both arms, input 45"] = {
        "expected_power_ratio_each_arm (Malus cos²0)": 1.0,
        "one_route_arm_power_ratio": float(
            np.sum(one.arm_intensity[0]) / np.sum(fj.run_scene(scene, config).arm_intensity[0])
        ),
        "two_route_arm_power_ratio": float(
            np.sum(two.arm_intensity[0]) / np.sum(fj.run_scene(scene, config).arm_intensity[0])
        ),
        "two_vs_one_I_rel_l2": mt.rel_l2(two.intensity, one.intensity),
        "two_pair_form_vs_its_own_literal_sum_rel_l2": mt.rel_l2(two.intensity, literal.images[0]),
        "literal_vs_one_rel_l2": mt.rel_l2(literal.images[0], one.intensity),
        "V_one": mt.v_mutual(one.mutual[(0, 1)], *one.arm_intensity),
        "V_two": mt.v_mutual(two.mutual[(0, 1)], *two.arm_intensity),
    }
    # a unitary mix: the same comparison must be clean (the cross term is exactly the one J keeps at 0)
    hwp = {1: (("BS2:T", half_wave(math.pi / 8.0)),)}
    one = vf.run_vector_scene(scene, config, VectorSource(**both, inserts=hwp))
    literal = vf.LiteralSum()
    two = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=hwp), literal=literal)
    out["HWP 22.5 on arm B, input 45 (unitary)"] = {
        "two_vs_one_I_rel_l2": mt.rel_l2(two.intensity, one.intensity),
        "two_pair_form_vs_its_own_literal_sum_rel_l2": mt.rel_l2(two.intensity, literal.images[0]),
    }
    # circular input through a QWP pair: unitary again
    q = {0: (("BS2:R", quarter_wave(math.pi / 4)),), 1: (("BS2:T", quarter_wave(-math.pi / 4)),)}
    one = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=1j * SQ, inserts=q))
    two = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=1j * SQ, y_field="same", inserts=q))
    out["QWP pair, circular input"] = {"two_vs_one_I_rel_l2": mt.rel_l2(two.intensity, one.intensity)}
    return out


# --- y wider or narrower than x: the plan's grid, M and window are taken on x -----------------------------------------


def check_scale() -> dict:
    """Plan line 298: x and y amplitudes differ, each component one replay. E7 checked θ_y = 0.75 θ. Here θ_y from 0.25θ
    to 2θ, on the x job's own M and window, against the dense emitter sum at the y beam's own w."""
    rows = []
    with common.cpu_slots(1):
        for far, d_um, field_n in ((False, 397.5, 128), (True, 291.5, 512)):
            scene = bs.s_s(d_um, far=far)
            a = 1.0 if far else 0.2
            half = 9.5 if far else 8.0
            m = None if not far else (15, 5)  # a far frame's own rule is minutes per job: the point is the y beam
            config = JobConfig(field_n=field_n, det_n=128, surface_model="straight", m=m)
            base = fj.plan_job(scene, config)
            for scale in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                source = VectorSource(jx=0.0, jy=1.0, y_field="theta", y_theta_scale=scale)
                try:
                    res = vf.run_vector_scene(scene, config, source)
                except Exception as e:  # noqa: BLE001 - a refusal is a result here
                    rows.append({"far": far, "d_um": d_um, "scale": scale, "error": repr(e)})
                    continue
                u_axis, v_axis = res.det.axes_xy()
                step = max(1, res.det.nx // 64)
                sc = ref.SSScene(d=d_um * 1e-3, a=a, half=half, w=2.0 * scale)
                mom = ref.ss_maps_on(sc, u_axis[::step], v_axis[::step], 400 if far else 200, 30 if far else 10)
                ia = res.arm_intensity[0][::step, ::step]
                s = float(np.sum(ia * mom["ia"]) / np.sum(mom["ia"] ** 2))
                i_ref = s * (mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))
                rule_scene = replace(scene, source=replace(scene.source, theta_rad=scene.source.theta_rad * scale))
                rule_config = replace(config, m=None) if far else config
                rule_y = fj.plan_job(rule_scene, rule_config)
                rows.append(
                    {
                        "far": far,
                        "d_um": d_um,
                        "scale": scale,
                        "m_used": list(res.m),
                        "m_rule_of_y_alone": list(rule_y.m),
                        "field_half_mm": 0.5 * base.grid.nx * base.grid.dx if hasattr(base.grid, "nx") else None,
                        "I_rel_l2": mt.rel_l2(res.intensity[::step, ::step], i_ref),
                        "V_job": mt.v_mutual(res.mutual[(0, 1)], *res.arm_intensity),
                        "V_ref": mt.v_mutual(mom["m"], mom["ia"], mom["ib"]),
                        "defects": list(res.defects),
                        "warnings": dict(res.warnings),
                    }
                )
    return {"rows": rows}


# --- the Jones map on a non-uniform arm -------------------------------------------------------------------------------


def lens_arm_scene(
    f2: float, after_fold: float, *, half: float = 3.0, n_det: int = 128, two_arms: bool = False
) -> bs.Scene:
    """A point emitter, the collimator, a lens f2 at the bench origin, a 45° fold 30 mm behind it, a detector
    ``after_fold`` behind the fold: the beam converges, each ray's vector turned by the lens. ``two_arms``: a splitter
    before the lens gives an arm with no lens, ending on the same detector along the same direction."""
    n = ref.unit((1.0, -1.0, 0.0))
    source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=(0.0, 0.0), theta_rad=0.02)
    parts = [
        bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
        bs.Part("L2", "lens_ideal", (0.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": f2}),
        bs.Part("M", "mirror", (30.0, 0.0, 0.0), tuple(n), 19.0),
    ]
    det = bs.Detector("D", (30.0, after_fold, 0.0), (0.0, -1.0, 0.0), bs.X, half, n_det)
    arms = [bs._arm("COL:P", "L2:P", "M:R", "D")]
    return bs.Scene("LENSARM", {}, tuple(parts), source, (det,), 128, tuple(arms), ("mutual",))


def map_ref(result, f2: float, after_fold: float, jx: complex, jy: complex) -> tuple[np.ndarray, dict]:
    """Per pixel, the conductor and minimal rotation on the ray that lands there, closed form: lens height h from the
    pixel by the convergence (thin lens, collimated in), rotated from +x to the ray, reflected by the fold."""
    u_axis, v_axis = result.det.axes_xy()
    # D: normal -y, u = +x, v = normal x u = (-y) x x = +z. After the fold: direction +y; before it: +x
    xx, vv = np.meshgrid(u_axis, v_axis)
    length = 30.0 + after_fold
    scale = 1.0 - length / f2  # det height / lens height for a collimated input
    n = ref.unit((1.0, -1.0, 0.0))
    # bench coordinates before the fold: transverse (y_b, z_b) at the lens; the fold maps +x -> +y, +y -> +x, z -> z
    hx_det = xx  # detector +x comes from bench +y before the fold
    hz_det = vv
    h_y = hx_det / scale
    h_z = hz_det / scale
    d1 = np.stack([np.ones_like(h_y), -h_y / f2, -h_z / f2], axis=-1)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    d0 = np.array([1.0, 0.0, 0.0])
    ex, ey = np.array(bs.Y, dtype=float), np.cross(d0, np.array(bs.Y, dtype=float))
    e0 = jx * ex + jy * ey
    a = np.cross(d0, d1)
    c = np.sum(d0 * d1, axis=-1, keepdims=True)
    e1 = c * e0 + np.cross(a, e0) + np.sum(a * e0, axis=-1, keepdims=True) * a / (1.0 + c)
    e2 = -(e1 - 2.0 * np.sum(e1 * n, axis=-1, keepdims=True) * n)
    return np.moveaxis(e2, -1, 0), {"scale": scale}


def check_map() -> dict:
    out: dict = {"cases": []}
    with common.cpu_slots(1):
        for f2, after_fold, half in (
            (60.0, 10.0, 3.0),
            (30.0, -10.0, 3.0),
            (200.0, 40.0, 8.0),
            (60.0, 30.0, 3.0),
            (60.0, 28.0, 0.5),  # |det A| ratio (1 - L/f)^2 = 1.11e-3: just above plan line 299's 1e-3
            (60.0, 28.2, 0.5),  # 9.0e-4: just below
        ):
            # after_fold < 0 would be behind the fold; keep the sign meaningful below
            after = abs(after_fold)
            scene = lens_arm_scene(f2, after, half=half)
            config = JobConfig(field_n=256, det_n=128, m=(1, 1), surface_model="ray", promote=False)
            try:
                plan = fj.plan_job(scene, config)
                source = VectorSource(jones="map")
                jones = vf.plan_jones(plan, source)
                arm_map = vf.fan_jones_map(plan, 0, jones[0], source)
                frame = np.asarray(plan.centre_arms[0].field.frame.matrix, dtype=float)
                det_origin = np.asarray(plan.det.frame.matrix, dtype=float)[:3, 3]
                from proto import compose as cmp

                _, _, zeta, _ = cmp.frame_coordinates(plan.centre_arms[0].field.frame, plan.det)
                result = fj.run_job(plan)
                mine, info = map_ref(result, f2, after, 1.0 + 0j, 0.0 + 0j)
                lit = result.intensity >= 1e-2 * float(result.intensity.max())
                err = np.max(np.abs(arm_map.vector - mine), axis=0)
                row = {
                    "f2": f2,
                    "after_fold": after,
                    "lens_to_det": 30.0 + after,
                    "det_a_ratios_last_over_max": arm_map.det_a[-1] / max(arm_map.det_a),
                    "defining_index": arm_map.defining_index,
                    "n_surfaces": len(arm_map.det_a),
                    "degenerate": arm_map.degenerate,
                    "zeta_mm_at_centre": float(zeta[zeta.shape[0] // 2, zeta.shape[1] // 2]),
                    "frame_origin_minus_det": (frame[:3, 3] - det_origin).tolist(),
                    "lit_pixels": int(np.count_nonzero(lit)),
                    "map_vs_ref_max_abs_lit": float(np.max(err[lit])),
                    "ref_transverse_spread": float(np.max(np.abs(mine[1:] ** 2).sum(axis=0)[lit])) ** 0.5,
                    "ez_max_ref_on_lit": float(np.max(np.abs(mine[2])[lit])),
                    "ex_along_x_map_max": float(np.max(np.abs(arm_map.vector[0])[lit])),
                    "ex_along_x_ref_max": float(np.max(np.abs(mine[0])[lit])),
                }
                # planted: with no lens rotation the reference must disagree with the map when there is a real spread
                chief = jones[0].vector((1.0, 0.0))
                row["chief_vs_ref_max_abs_lit"] = float(
                    np.max(np.max(np.abs(chief[:, None, None] - mine), axis=0)[lit])
                )
                real = vf.run_vector_scene(scene, config, source)
                row["warnings"] = dict(real.warnings)
                row["power_ratio_map_over_scalar"] = float(np.sum(real.intensity) / np.sum(result.intensity))
                out["cases"].append(row)
            except Exception as e:  # noqa: BLE001 - what the route does outside its range is the finding
                out["cases"].append({"f2": f2, "after_fold": after, "error": repr(e)[:300]})
        # refusal: the map route with an insert
        scene = lens_arm_scene(60.0, 10.0)
        config = JobConfig(field_n=256, det_n=128, m=(1, 1), surface_model="ray", promote=False)
        try:
            vf.run_vector_scene(scene, config, VectorSource(jones="map", inserts={0: (("M:R", half_wave(0.3)),)}))
            out["map_with_insert"] = "ran"
        except ValueError as e:
            out["map_with_insert"] = f"refused: {e}"
    return out


# --- a lens that deflects the chief, then a mirror: arm_jones keeps the direction as it was ---------------------------


def check_lensframe() -> dict:
    """Plan line 299's chain on an arm whose chief a lens turns: a decentred ideal lens, then a fold. ``arm_jones``
    calls transmission the identity; the pipeline's ``Field.frame`` follows the real chief."""
    rows = []
    for h in (0.0, 1.0, 5.0):
        n = ref.unit((1.0, -1.0, 0.0))
        source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=(0.0, 0.0), theta_rad=0.02)
        parts = (
            bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
            bs.Part("L2", "lens_ideal", (0.0, h, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
            bs.Part("M", "mirror", (30.0, 0.0, 0.0), tuple(n), 19.0),
        )
        det = bs.Detector("D", (30.0, 50.0, 0.0), (0.0, -1.0, 0.0), bs.X, 6.0, 64)
        scene = bs.Scene(
            "DECENTRED", {}, parts, source, (det,), 128, (bs._arm("COL:P", "L2:P", "M:R", "D"),), ("mutual",)
        )
        config = JobConfig(field_n=128, det_n=64, m=(1, 1), surface_model="ray", promote=False)
        try:
            plan = fj.plan_job(scene, config)
            jones = vf.plan_jones(plan, VectorSource())
            frame = np.asarray(plan.centre_arms[0].field.frame.matrix, dtype=float)
            rows.append(
                {
                    "h_mm": h,
                    "expected_chief_turn_rad": h / 100.0,
                    "basis_vs_frame_max_abs": max(
                        float(np.max(np.abs(frame[:3, 0] - jones[0].basis[0]))),
                        float(np.max(np.abs(frame[:3, 1] - jones[0].basis[1]))),
                        float(np.max(np.abs(frame[:3, 2] - jones[0].direction))),
                    ),
                }
            )
        except Exception as e:  # noqa: BLE001
            rows.append({"h_mm": h, "error": repr(e)[:300]})
    return {"rows": rows}


CHECKS = {
    "chain": check_chain,
    "ss": check_ss,
    "odd": check_odd,
    "cross": check_cross,
    "scale": check_scale,
    "map": check_map,
    "lensframe": check_lensframe,
}


def main() -> int:
    names = sys.argv[1:] or list(CHECKS)
    for name in names:
        print(f"=== {name}", flush=True)
        show(CHECKS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
