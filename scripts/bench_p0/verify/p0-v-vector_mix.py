"""p0-v-vector: two components of different amplitude through an arm that mixes them, and non-unitary inserts.

E7's mixing row uses one amplitude for x and y (``y_field="same"``), where a swap of the pair table's indices cannot
show; its ``two_cross`` route is only timed. The reference here writes plan line 300 out per emitter, with this file's
own Jones vectors and fields, so nothing of the pair form is in it. Never official.

    uv run python scripts/bench_p0/verify/p0-v-vector_mix.py mix        # theta + HWP: pair form against my literal sum
    uv run python scripts/bench_p0/verify/p0-v-vector_mix.py nonunitary # polarizer on each route: Malus against the job
    uv run python scripts/bench_p0/verify/p0-v-vector_mix.py bsign      # the splitter's conductor sign
    uv run python scripts/bench_p0/verify/p0-v-vector_mix.py guard      # official guards on planted accuracy tables
    uv run python scripts/bench_p0/verify/p0-v-vector_mix.py same45     # 45 deg input, two replays, against scalar
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import e7_vector as e7  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource, half_wave  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_job", Path(__file__).with_name("p0-v-vector_job.py"))
job = importlib.util.module_from_spec(_spec)
sys.modules["v_job"] = job
_spec.loader.exec_module(job)
ref = job.ref
my_chain = job.my_chain
polarizer = job.polarizer

SQ = math.sqrt(0.5)


def show(obj) -> None:
    print(
        json.dumps(obj, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    )


def literal_reference(sc_x, sc_y, scene, inserts, u_axis, v_axis, n_ex, n_ey, *, swap_y: bool = False) -> np.ndarray:
    """``I = mean_e sum_c |sum_a (p_a,x,c U_a,x + p_a,y,c U_a,y)|^2`` with fields and vectors of this file.
    ``swap_y``: the planted defect, arm b's y field used under arm b's x vector and the other way round."""
    arms = scene.arms_at(scene.detector.id)
    px = [my_chain(scene, arms[k], inserts.get(k, ()), np.array([SQ, 0.0], complex)) for k in (0, 1)]
    py = [my_chain(scene, arms[k], inserts.get(k, ()), np.array([0.0, SQ], complex)) for k in (0, 1)]
    yy, zz = np.meshgrid(u_axis, -v_axis, indexing="xy")
    ex = (np.arange(n_ex) - n_ex / 2 + 0.5) * (sc_x.a / n_ex)
    ey = (np.arange(n_ey) - n_ey / 2 + 0.5) * (sc_x.a / n_ey)
    total = np.zeros_like(yy)
    for xe in ex:
        for ye in ey:
            uax = ref.emitter_field(sc_x, xe, ye, "a", yy, zz)
            ubx = ref.emitter_field(sc_x, xe, ye, "b", yy, zz)
            uay = ref.emitter_field(sc_y, xe, ye, "a", yy, zz)
            uby = ref.emitter_field(sc_y, xe, ye, "b", yy, zz)
            if swap_y:
                ubx, uby = uby, ubx
            for c in range(3):
                e = px[0][c] * uax + py[0][c] * uay + px[1][c] * ubx + py[1][c] * uby
                total += np.abs(e) ** 2
    return total / (n_ex * n_ey)


def check_mix() -> dict:
    rows = []
    with common.cpu_slots(1):
        for d_um, phi_deg in ((132.5, 22.5), (397.5, 10.0), (132.5, 45.0)):
            scene = bs.s_s(d_um)
            config = JobConfig(field_n=128, det_n=64, surface_model="straight")
            inserts = {1: (("BS2:T", half_wave(math.radians(phi_deg))),)}
            source = VectorSource(jx=SQ, jy=SQ, y_field="theta", inserts=inserts)
            got = vf.run_vector_scene(scene, config, source)
            one_amp = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="same", inserts=inserts))
            literal = vf.LiteralSum()
            lit = vf.run_vector_scene(scene, config, source, literal=literal)
            u_axis, v_axis = got.det.axes_xy()
            sc_x = ref.SSScene(d=d_um * 1e-3, w=2.0)
            sc_y = ref.SSScene(d=d_um * 1e-3, w=1.5)
            mine = literal_reference(sc_x, sc_y, scene, inserts, u_axis, v_axis, 200, 10)
            swapped = literal_reference(sc_x, sc_y, scene, inserts, u_axis, v_axis, 200, 10, swap_y=True)
            s = float(np.sum(got.intensity * mine) / np.sum(mine**2))
            rows.append(
                {
                    "d_um": d_um,
                    "hwp_deg": phi_deg,
                    "m": list(got.m),
                    "scale": s,
                    "job_vs_my_literal_rel_l2": mt.rel_l2(got.intensity, s * mine),
                    "planted_swap_y_rel_l2": mt.rel_l2(got.intensity, s * swapped),
                    "job_vs_their_literal_rel_l2": mt.rel_l2(lit.intensity, literal.images[0]),
                    "one_amplitude_vs_my_literal_rel_l2": mt.rel_l2(one_amp.intensity, s * mine),
                }
            )
    return {"rows": rows}


def check_nonunitary() -> dict:
    """Arm b behind a polarizer at 45°, x input: arm b's power is cos²45° = 1/2 (Malus), V from §6.2's formula."""
    scene = bs.s_s(132.5)
    config = JobConfig(field_n=128, det_n=64, m=(9, 3), surface_model="straight")
    pol = polarizer(math.pi / 4.0)
    inserts = {1: (("BS2:T", pol),)}
    scalar = fj.run_scene(scene, config)
    p_b = float(np.sum(scalar.arm_intensity[1]))
    v_s = mt.v_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity)
    arms = scene.arms_at(scene.detector.id)
    st = np.array([1.0, 0.0], dtype=complex)
    ea, eb = my_chain(scene, arms[0], [], st), my_chain(scene, arms[1], inserts[1], st)
    ov = abs(complex(np.vdot(eb, ea)))
    i_a, i_b = float(np.sum(scalar.arm_intensity[0])), p_b
    expected_v = 2.0 * ov * (v_s * (i_a + i_b) / 2.0) / (i_a + float(np.vdot(eb, eb).real) * i_b)
    rows: dict = {"expected": {"arm_b_power": float(np.vdot(eb, eb).real), "overlap": ov, "V": expected_v}}
    both = {"jx": SQ, "jy": SQ, "y_field": "same"}
    for title, source in (
        ("one (uniform)", VectorSource(inserts=inserts)),
        ("emitter", VectorSource(jones="emitter", inserts=inserts)),
        ("two, x and y, 45° input", VectorSource(**both, inserts=inserts)),
    ):
        res = vf.run_vector_scene(scene, config, source)
        rows[title] = {
            "arm_b_power_ratio": float(np.sum(res.arm_intensity[1])) / p_b,
            "V": mt.v_mutual(res.mutual[(0, 1)], *res.arm_intensity),
        }
    # the literal sum on the 45° two-replay route is plan line 300 itself: what the pair form should have given
    literal = vf.LiteralSum()
    two = vf.run_vector_scene(scene, config, VectorSource(**both, inserts=inserts), literal=literal)
    one45 = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, inserts=inserts))
    rows["45° input"] = {
        "two_pair_vs_literal_rel_l2": mt.rel_l2(two.intensity, literal.images[0]),
        "literal_vs_one_rel_l2": mt.rel_l2(literal.images[0], one45.intensity),
        "arm_b_power_ratio_one": float(np.sum(one45.arm_intensity[1])) / p_b,
        "arm_b_power_ratio_two": float(np.sum(two.arm_intensity[1])) / p_b,
    }
    return rows


def check_bsign() -> dict:
    """Plan line 301 names mirrors only; the lane gives a splitter's reflection the conductor's sign too. Mine with and
    without that sign, on each scene's pair: the note says it changes nothing on an MZ."""

    def overlap(scene, arms, state, bs_sign: bool) -> float:
        out = []
        for arm in arms:
            d = np.asarray(scene.source.direction, dtype=float)
            ex = np.asarray(scene.source.x_axis, dtype=float)
            ey = np.cross(d, ex)
            e = state[0] * ex + state[1] * ey
            for token in arm.path[:-1]:
                part_id, _, event = token.partition(":")
                if event == "R":
                    part = scene.part(part_id)
                    n = ref.unit(part.normal)
                    sign = -1.0 if (part.kind == "mirror" or bs_sign) else +1.0
                    e = sign * (e - 2.0 * (e @ n) * n)
                    d = ref.reflect(d, n)
            out.append(e)
        return float(np.real(np.vdot(out[1], out[0])))

    rows = []
    odd = job.odd_scene()
    scenes = {
        "S-S D1": (bs.s_s(132.5), "D1"),
        "S-S D2": (bs.s_s(132.5), "D2"),
        "S-TS D1": (bs.s_ts(133.0, 0.0645), "D1"),
        "S-TS D2": (bs.s_ts(133.0, 0.0645), "D2"),
        "odd D1": (odd, "D1"),
        "odd D2": (odd, "D2"),
        "S-T Michelson": (bs.s_t(0.0), "D"),
    }
    for name, (scene, det) in scenes.items():
        arms = scene.arms_at(det)
        for label, state in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("45", (SQ, SQ))):
            rows.append(
                {
                    "scene": name,
                    "state": label,
                    "with_sign": overlap(scene, arms, state, True),
                    "without_sign": overlap(scene, arms, state, False),
                }
            )
    return {"rows": rows, "any_difference": any(abs(r["with_sign"] - r["without_sign"]) > 1e-9 for r in rows)}


def check_guard() -> dict:
    """``accuracy_on_rule_grids`` on planted rows: is a stale final combination refused, or only a rule grid?"""
    good = {"scene": "S-S", "label": "d_um=0", "grids": "E2 최종 조합 (커밋 ebd1a48)"}
    other_commit = {"scene": "S-S", "label": "d_um=0", "grids": "E2 최종 조합 (커밋 0000000)"}
    rule = {"scene": "S-S", "label": "d_um=0", "grids": "규칙 격자 (E2 미보고)"}
    return {
        "current final": e7.accuracy_on_rule_grids({"v_cases": [good]}),
        "an older final combination": e7.accuracy_on_rule_grids({"v_cases": [other_commit]}),
        "rule grid": e7.accuracy_on_rule_grids({"v_cases": [rule]}),
        "no v_cases at all (empty accuracy)": e7.accuracy_on_rule_grids({}),
    }


def check_same45() -> dict:
    """AC-42's 45° row: two replays of one amplitude against scalar, the orthogonal pair as a difference of two maps"""
    near = JobConfig(field_n=128, det_n=128, surface_model="straight")
    broad = JobConfig(field_n=128, det_n=128, levels=e7.LEVELS_EXTENT, n_env=3, surface_model="straight")
    rows = []
    with common.cpu_slots(1):
        for title, scene, config in (
            ("S-S u=0.5", bs.s_s(132.5), near),
            ("S-TS d=133 opd=4", bs.s_ts(133.0, 0.0645), broad),
        ):
            scalar = fj.run_scene(scene, config)
            peak = float(np.max(scalar.intensity))
            same = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="same"))
            orth = vf.run_vector_scene(
                scene, config, VectorSource(jx=SQ, jy=SQ, y_field="same", inserts={1: (("BS2:T", half_wave(0.0)),)})
            )
            rows.append(
                {
                    "scene": title,
                    "rel_l2": mt.rel_l2(same.intensity, scalar.intensity),
                    "max_over_peak": float(np.max(np.abs(same.intensity - scalar.intensity))) / peak,
                    "orth_V_mutual": mt.v_mutual(orth.mutual[(0, 1)], *orth.arm_intensity),
                    "orth_V_pixel_max": float(
                        np.max(
                            mt.v_map_from_mutual(orth.mutual[(0, 1)], *orth.arm_intensity)[
                                scalar.intensity > 0.01 * peak
                            ]
                        )
                    ),
                }
            )
    return {"rows": rows}


CHECKS = {
    "mix": check_mix,
    "nonunitary": check_nonunitary,
    "bsign": check_bsign,
    "guard": check_guard,
    "same45": check_same45,
}


def main() -> int:
    for name in sys.argv[1:] or list(CHECKS):
        print(f"=== {name}", flush=True)
        show(CHECKS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
