"""p0-v-vector: two replays and single-arm bits on L5, the level E2's final S-S takes at d = 2199.5.

E7's accuracy rows never run L5: ``V_CASES``, ``BIT_CASES`` and the two-replay row all sit on frames without it, while
the clock times ``two`` on L5 at the far end of S-S. Here L5 against the same job without it, and against the dense
reference, on small emitter grids. Never official.

    uv run python scripts/bench_p0/verify/p0-v-vector_l5.py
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
import e7_vector as e7  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource, half_wave  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_more", Path(__file__).with_name("p0-v-vector_more.py"))
more = importlib.util.module_from_spec(_spec)
sys.modules["v_more"] = more
_spec.loader.exec_module(more)
ref = more.ref

SQ = math.sqrt(0.5)
L5 = "L5"


def show(obj) -> None:
    print(
        json.dumps(obj, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    )


def bits_on_l5() -> list[dict]:
    """Single arm, x alone, on L5: the bit rows E7 runs only without it."""
    rows = []
    levels = frozenset({"L2", "L4", L5})
    for title, scene, config in (
        ("S-S far d=2199.5", bs.s_s(2199.5, far=True), JobConfig(field_n=512, det_n=128, m=(9, 3), levels=levels)),
        ("S-S near d=397.5", bs.s_s(397.5), JobConfig(field_n=128, det_n=128, m=(9, 3), levels=levels)),
    ):
        cf = replace(config, surface_model="straight")
        for arm_index in (0, 1):
            arm = scene.arms_at(scene.detector.id)[arm_index]
            one = replace(scene, arms=(arm,))
            a = fj.run_scene(one, cf)
            again = fj.run_scene(one, cf)
            none = vf.run_vector_scene(one, cf)
            zero = vf.run_vector_scene(one, cf, VectorSource(jy=1.0, y_field="zero"))
            rows.append(
                {
                    "scene": title,
                    "arm": " ".join(arm.signature),
                    "repeats": bool(np.array_equal(a.intensity, again.intensity)),
                    "y_none_bits": bool(np.array_equal(a.intensity, none.intensity)),
                    "y_zero_bits": bool(np.array_equal(a.intensity, zero.intensity)),
                    "replays": [a.n_replays, none.n_replays, zero.n_replays],
                }
            )
    return rows


def two_on_l5_mono() -> list[dict]:
    """``two`` on L5 against ``two`` without it, against the dense sums at the two widths, and a mixing arm too."""
    rows = []
    for far, d, field_n, m in ((True, 2199.5, 512, (117, 5)), (True, 132.5, 512, (29, 5)), (False, 397.5, 128, None)):
        scene = bs.s_s(d, far=far)
        base = JobConfig(field_n=field_n, det_n=128, m=m, surface_model="straight")
        with_l5 = replace(base, levels=frozenset({"L2", "L4", L5}))
        for title, source in (
            ("theta", VectorSource(jx=SQ, jy=SQ, y_field="theta")),
            (
                "theta + HWP 22.5",
                VectorSource(jx=SQ, jy=SQ, y_field="theta", inserts={1: (("BS2:T", half_wave(0.3927)),)}),
            ),
        ):
            got = vf.run_vector_scene(scene, with_l5, source)
            plain = vf.run_vector_scene(scene, base, source)
            row = {
                "far": far,
                "d": d,
                "route": title,
                "m": list(got.m),
                "replays": [got.n_replays, plain.n_replays],
                "L5_vs_no_L5_I_rel_l2": mt.rel_l2(got.intensity, plain.intensity),
                "V_L5": mt.v_mutual(got.mutual[(0, 1)], *got.arm_intensity),
                "V_no_L5": mt.v_mutual(plain.mutual[(0, 1)], *plain.arm_intensity),
            }
            if title == "theta":
                u_axis, v_axis = got.det.axes_xy()
                step = max(1, got.det.nx // 64)
                a = 1.0 if far else 0.2
                half = 9.5 if far else 8.0
                nx = max(300, 6 * (m[0] if m else 23))
                mx = ref.ss_maps_on(
                    ref.SSScene(d=d * 1e-3, a=a, half=half, w=2.0), u_axis[::step], v_axis[::step], nx, 15
                )
                my = ref.ss_maps_on(
                    ref.SSScene(d=d * 1e-3, a=a, half=half, w=1.5), u_axis[::step], v_axis[::step], nx, 15
                )
                both = mx["ia"] + mx["ib"] + 2.0 * np.real(mx["m"]) + my["ia"] + my["ib"] + 2.0 * np.real(my["m"])
                s = float(np.sum(got.intensity[::step, ::step] * both) / np.sum(both**2))
                row["L5_vs_ref_I_rel_l2"] = mt.rel_l2(got.intensity[::step, ::step], s * both)
                row["V_ref"] = mt.v_mutual(mx["m"] + my["m"], mx["ia"] + my["ia"], mx["ib"] + my["ib"])
            rows.append(row)
    return rows


def two_on_l5_broad() -> list[dict]:
    """S-TS on L5 and L1′: the combination the far end of S-TS may take. Against the same without L5 and the dense V."""
    rows = []
    for d, delta in ((1391.0, 0.0), (133.0, 4.0)):
        scene = bs.s_ts(d, bs.delta_t_for_opd_mm(delta, d))
        base = JobConfig(field_n=128, det_n=128, levels=e7.LEVELS_EXTENT, n_env=3, surface_model="straight")
        with_l5 = replace(base, levels=e7.LEVELS_EXTENT | {L5})
        source = VectorSource(jx=SQ, jy=SQ, y_field="theta")
        got = vf.run_vector_scene(scene, with_l5, source)
        plain = vf.run_vector_scene(scene, base, source)
        scalar = fj.run_scene(scene, with_l5)
        v_ref = more.v_ts(delta, d)
        o_x = math.exp(-((d * 1e-3) ** 2) / (2.0 * 2.0**2))
        o_y = math.exp(-((d * 1e-3) ** 2) / (2.0 * 1.5**2))
        rows.append(
            {
                "d": d,
                "delta": delta,
                "m": list(got.m),
                "L5_vs_no_L5_I_rel_l2": mt.rel_l2(got.intensity, plain.intensity),
                "V_L5": mt.v_mutual(got.mutual[(0, 1)], *got.arm_intensity),
                "V_no_L5": mt.v_mutual(plain.mutual[(0, 1)], *plain.arm_intensity),
                "V_ref": v_ref * (4.0 * o_x + 2.25 * o_y) / 6.25,
                "scalar_L5_V_area": mt.v_area(
                    scalar.mutual[(0, 1)], *scalar.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0
                ),
                "V_area_ref": v_ref,
            }
        )
    return rows


def main() -> int:
    with common.cpu_slots(1):
        show({"bits": bits_on_l5(), "mono": two_on_l5_mono(), "broad": two_on_l5_broad()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
