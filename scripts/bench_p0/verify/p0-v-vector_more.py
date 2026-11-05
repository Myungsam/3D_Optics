"""p0-v-vector: the rest of E7's rows against the reference, on small grids and E2's final S-S frames. Never official.

uv run python scripts/bench_p0/verify/p0-v-vector_more.py ts        # S-TS: V(delta, d) by a dense integral, sweep, two
uv run python scripts/bench_p0/verify/p0-v-vector_more.py tilt      # emitter route against each emitter's own vector
uv run python scripts/bench_p0/verify/p0-v-vector_more.py far       # S-S far frames at E2's final grids (minutes)
uv run python scripts/bench_p0/verify/p0-v-vector_more.py bits      # bit rows, planted y, map route
uv run python scripts/bench_p0/verify/p0-v-vector_more.py fourstep  # four real mirror steps against the reference
uv run python scripts/bench_p0/verify/p0-v-vector_more.py ports     # D2 and the two ports' power
uv run python scripts/bench_p0/verify/p0-v-vector_more.py frames    # my basis against the pipeline's Field.frame
uv run python scripts/bench_p0/verify/p0-v-vector_more.py census    # the rows on garbage fields
uv run python scripts/bench_p0/verify/p0-v-vector_more.py twomap    # the map route on two arms, one with a lens
uv run python scripts/bench_p0/verify/p0-v-vector_more.py scalefar  # y wider or narrower on the rule's M, far frame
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
from e2_samples import LEVELS_EXTENT, config_from  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource, half_wave, quarter_wave  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_job", Path(__file__).with_name("p0-v-vector_job.py"))
job = importlib.util.module_from_spec(_spec)
sys.modules["v_job"] = job
_spec.loader.exec_module(job)
ref = job.ref
my_chain = job.my_chain
lens_arm_scene = job.lens_arm_scene

SQ = math.sqrt(0.5)


def show(obj) -> None:
    print(
        json.dumps(obj, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    )


# --- S-TS: V(delta, d) against the plan's dense integral ------------------------------------------------------------


def gamma_ts(
    delta_um: float, d_um: float, a: float = 0.2, f: float = 100.0, lam0: float = 0.53, fwhm: float = 0.03
) -> complex:
    """Plan §6.4b before the modulus: int S(lam) (1/a) int exp(i 2 pi (delta cos al + d sin al) / lam) dx_e dlam."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    lam = np.linspace(lam0 - 5.0 * sigma, lam0 + 5.0 * sigma, 1601)
    s = np.exp(-((lam - lam0) ** 2) / (2.0 * sigma**2))
    s /= s.sum()
    x = (np.arange(801) - 400.0) * (a / 801)
    al = x / f
    phase = delta_um * np.cos(al) + d_um * np.sin(al)
    total = 0.0j
    for li, si in zip(lam, s, strict=True):
        total += si * np.mean(np.exp(2j * np.pi * phase / li))
    return complex(total)


def v_ts(delta_um: float, d_um: float) -> float:
    return abs(gamma_ts(delta_um, d_um))


def check_ts() -> dict:
    out: dict = {"table_check": {}, "rows": []}
    plan_table = {(133.0, 4.0): 0.3319, (400.0, 4.0): 0.1105, (0.0, 8.0): 0.0769, (66.0, 2.0): 0.7655}
    for (d, delta), plan_value in plan_table.items():
        out["table_check"][f"d={d:g},delta={delta:g}"] = {"mine": v_ts(delta, d), "plan_table": plan_value}
    config = JobConfig(field_n=128, det_n=128, levels=LEVELS_EXTENT, n_env=3, surface_model="straight")
    with common.cpu_slots(1):
        for d, delta in ((0.0, 0.0), (133.0, 4.0), (400.0, 4.0)):
            dt = bs.delta_t_for_opd_mm(delta, d)
            scene = bs.s_ts(d, dt)
            scalar = fj.run_scene(scene, config)
            arms = scene.arms_at(scene.detector.id)
            o = math.exp(-((d * 1e-3) ** 2) / (2.0 * 2.0**2))
            v_ref = v_ts(delta, d)
            v_job = mt.v_area(scalar.mutual[(0, 1)], *scalar.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0)
            row = {
                "d": d,
                "delta": delta,
                "m": list(scalar.m),
                "n_sigma": scalar.n_sigma,
                "V_area_job": v_job,
                "V_ref": v_ref,
                "usage": abs(v_job - v_ref) / (0.02 * max(v_ref, 0.2)),
                "sweep": [],
            }
            for deg in (0.0, 30.0, 60.0, 89.9, 90.0):
                inserts = {1: (("BS2:T", half_wave(math.radians(deg) / 2.0)),)}
                got = vf.with_output_jones(scalar, scene, VectorSource(inserts=inserts))
                st = np.array([1.0, 0.0], dtype=complex)
                ov = complex(np.vdot(my_chain(scene, arms[1], inserts[1], st), my_chain(scene, arms[0], [], st)))
                v = mt.v_area(got.mutual[(0, 1)], *got.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0)
                row["sweep"].append({"deg": deg, "my_overlap": ov.real, "V_job": v, "V_ref": abs(ov) * v_ref})
            theta = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="theta"))
            wx, wy = 2.0, 1.5
            ox, oy = o, math.exp(-((d * 1e-3) ** 2) / (2.0 * wy**2))
            v_two_ref = v_ref * (wx**2 * ox + wy**2 * oy) / (wx**2 + wy**2)
            row["two_theta"] = {
                "n_replays": [scalar.n_replays, theta.n_replays],
                "V_mutual_job": mt.v_mutual(theta.mutual[(0, 1)], *theta.arm_intensity),
                "V_mutual_ref": v_two_ref,
                "power_ratio_job": float(np.sum(theta.arm_intensity[0]) / np.sum(scalar.arm_intensity[0])),
                "power_ratio_ref": 0.5 * (1.0 + (wy / wx) ** 2),
            }
            out["rows"].append(row)
    return out


# --- the emitter route against each emitter's own vector -------------------------------------------------------------


def my_chain_vec(scene: bs.Scene, arm: bs.Arm, inserts, e0: np.ndarray) -> np.ndarray:
    """``my_chain`` on a bench 3-vector, with the part along the carried direction kept."""
    d = np.asarray(scene.source.direction, dtype=float)
    ex = np.asarray(scene.source.x_axis, dtype=float)
    ey = np.cross(d, ex)
    e = e0.astype(complex)
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            n = ref.unit(scene.part(part_id).normal)
            e = -(e - 2.0 * (e @ n) * n)
            d = ref.reflect(d, n)
            ex = ref.reflect(ex, n)
            ey = np.cross(d, ex)
        for at, j in inserts:
            if at == token:
                p = np.asarray(j) @ np.array([ex @ e, ey @ e])
                e = p[0] * ex + p[1] * ey + (d @ e) * d
    return e


def tilt_reference(sc, scene, inserts, u_axis, v_axis, n_ex: int, n_ey: int) -> dict:
    """Sum over emitters of ``g_e U_a U_b*`` with ``g_e`` from each emitter's vector, turned from the axis to its chief
    on the way to the collimator centre by Rodrigues, then the arm's conductor and insert."""
    d0 = np.asarray(scene.source.direction, dtype=float)
    x0 = np.asarray(scene.source.x_axis, dtype=float)
    src = np.asarray(scene.source.position, dtype=float)
    col = np.asarray(scene.part("COL").position, dtype=float)
    arms = scene.arms_at(scene.detector.id)
    yy, zz = np.meshgrid(u_axis, -v_axis, indexing="xy")
    ex = (np.arange(n_ex) - n_ex / 2 + 0.5) * (sc.a / n_ex)
    ey = (np.arange(n_ey) - n_ey / 2 + 0.5) * (sc.a / n_ey)
    y0 = np.cross(d0, x0)
    ia, ib, m = np.zeros_like(yy), np.zeros_like(yy), np.zeros_like(yy, dtype=complex)
    g_mean, g_alpha2 = 0.0j, 0.0
    for xe in ex:
        for ye in ey:
            de = ref.unit(col - (src + xe * x0 + ye * y0))
            a_ = np.cross(d0, de)
            c = float(d0 @ de)
            e0 = c * x0 + np.cross(a_, x0) + (x0 @ a_) * a_ / (1.0 + c)
            ea = my_chain_vec(scene, arms[0], inserts.get(0, ()), e0)
            eb = my_chain_vec(scene, arms[1], inserts.get(1, ()), e0)
            g = complex(np.vdot(eb, ea))
            ua = ref.emitter_field(sc, xe, ye, "a", yy, zz)
            ub = ref.emitter_field(sc, xe, ye, "b", yy, zz)
            ia += np.abs(ua) ** 2
            ib += np.abs(ub) ** 2
            m += g * ua * np.conj(ub)
            g_mean += g
            g_alpha2 += (xe / sc.f) ** 2
    n = n_ex * n_ey
    return {"ia": ia / n, "ib": ib / n, "m": m / n, "g_mean": g_mean / n, "alpha_x2_mean": g_alpha2 / n}


def check_tilt() -> dict:
    rows = []
    inserts = {1: (("BS2:T", half_wave(math.pi / 4.0)),)}
    with common.cpu_slots(1):
        for d, far, field_n, m, nx, ny in (
            (0.0, False, 128, (7, 7), 40, 40),
            (132.5, False, 128, None, 80, 20),
            (397.5, False, 128, None, 200, 20),
            (0.0, True, 512, (7, 7), 40, 40),
            (132.5, True, 512, (29, 15), 300, 30),
        ):
            scene = bs.s_s(d, far=far)
            config = JobConfig(field_n=field_n, det_n=128, m=m, surface_model="straight")
            got = vf.run_vector_scene(scene, config, VectorSource(jones="emitter", inserts=inserts))
            u_axis, v_axis = got.det.axes_xy()
            step = max(1, got.det.nx // 64)
            sc = ref.SSScene(d=d * 1e-3, a=1.0 if far else 0.2, half=9.5 if far else 8.0)
            mom = tilt_reference(sc, scene, inserts, u_axis[::step], v_axis[::step], nx, ny)
            total = mom["ia"] + mom["ib"]
            lit = total >= 0.1 * float(total.max())
            job_total = got.arm_intensity[0] + got.arm_intensity[1]
            job_lit = job_total >= 0.1 * float(job_total.max())
            rows.append(
                {
                    "d": d,
                    "far": far,
                    "m": list(got.m),
                    "V_mutual_job": mt.v_mutual(got.mutual[(0, 1)], *got.arm_intensity),
                    "V_mutual_ref": mt.v_mutual(mom["m"], mom["ia"], mom["ib"]),
                    "V_pixel_max_job": float(
                        np.max(mt.v_map_from_mutual(got.mutual[(0, 1)], *got.arm_intensity)[job_lit])
                    ),
                    "V_pixel_max_ref": float(np.max(mt.v_map_from_mutual(mom["m"], mom["ia"], mom["ib"])[lit])),
                    "mean_g_ref": abs(mom["g_mean"]),
                    "alpha_x2_ref": mom["alpha_x2_mean"],
                }
            )
    return {"rows": rows}


# --- S-S far frames at E2's final combination ------------------------------------------------------------------------


def check_far() -> dict:
    finals = {row["label"]: row["final"] for row in common.read_result("E2.S-S")["params"]["cases"]}
    rows = []
    with common.cpu_slots(1):
        for d, label in ((2199.5, "d_um=2199.5,far=1"), (132.5, "d_um=132.5,far=1"), (556.5, "d_um=556.5,far=1")):
            scene = bs.s_s(d, far=True)
            config = config_from(finals[label])
            scalar = fj.run_scene(scene, config)
            u_axis, v_axis = scalar.det.axes_xy()
            step = max(1, scalar.det.nx // 64)
            sc = ref.SSScene(d=d * 1e-3, a=1.0, half=9.5)
            n_ex = 700 if d > 1000 else 400
            mom = ref.ss_maps_on(sc, u_axis[::step], v_axis[::step], n_ex, 30)
            ia = scalar.arm_intensity[0][::step, ::step]
            s = float(np.sum(ia * mom["ia"]) / np.sum(mom["ia"] ** 2))
            i_ref = s * (mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))
            o = math.exp(-((d * 1e-3) ** 2) / (2.0 * 2.0**2))
            v_job = mt.v_area(scalar.mutual[(0, 1)], *scalar.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0)
            v_plan = ref.v_ref_integral(ref.SSScene(d=d * 1e-3, a=1.0))
            row = {
                "label": label,
                "levels": sorted(config.levels),
                "m": list(scalar.m),
                "job_s": scalar.seconds.get("total"),
                "I_rel_l2": mt.rel_l2(scalar.intensity[::step, ::step], i_ref),
                "V_area_job": v_job,
                "V_area_ref_plan": v_plan,
                "usage_cos0": abs(v_job - v_plan) / (0.02 * max(v_plan, 0.2)),
                "O": o,
                "sweep_rel_dev_max": 0.0,
            }
            for deg in (30.0, 60.0, 89.9):
                got = vf.with_output_jones(
                    scalar, scene, VectorSource(inserts={1: (("BS2:T", half_wave(math.radians(deg) / 2.0)),)})
                )
                v = mt.v_mutual(got.mutual[(0, 1)], *got.arm_intensity)
                base = mt.v_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity)
                expected = math.cos(math.radians(deg))
                row["sweep_rel_dev_max"] = max(row["sweep_rel_dev_max"], abs(v / base - expected) / expected)
            if "L5" in config.levels:
                source = VectorSource(jx=SQ, jy=SQ, y_field="theta")
                two = vf.run_vector_scene(scene, config, source)
                mom_y = ref.ss_maps_on(
                    ref.SSScene(d=d * 1e-3, a=1.0, half=9.5, w=1.5), u_axis[::step], v_axis[::step], n_ex, 30
                )
                both = mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"])
                both_y = mom_y["ia"] + mom_y["ib"] + 2.0 * np.real(mom_y["m"])
                row["two_on_L5"] = {
                    "job_s": two.seconds.get("total"),
                    "I_rel_l2_ref": mt.rel_l2(two.intensity[::step, ::step], 0.5 * s * (both + both_y)),
                    "V_mutual_job": mt.v_mutual(two.mutual[(0, 1)], *two.arm_intensity),
                    "V_mutual_ref": mt.v_mutual(
                        0.5 * (mom["m"] + mom_y["m"]), 0.5 * (mom["ia"] + mom_y["ia"]), 0.5 * (mom["ib"] + mom_y["ib"])
                    ),
                    "n_replays": two.n_replays,
                }
            rows.append(row)
    return {"rows": rows}


# --- bits ------------------------------------------------------------------------------------------------------------


def check_bits() -> dict:
    rows = []
    config = JobConfig(field_n=128, det_n=256, surface_model="straight")
    near = bs.s_s(397.5)
    with common.cpu_slots(1):
        for title, scene, cf in (
            ("S-S u=1.5 final grid", near, config),
            ("S-TS d=133 opd=4 small", bs.s_ts(133.0, 0.0645), replace(config, m=(5, 3), n_sigma=3)),
            ("S-S D2 (odd count)", replace(near, detectors=(near.detectors[1], near.detectors[0])), config),
        ):
            for arm_index in (0, 1):
                arm = scene.arms_at(scene.detector.id)[arm_index]
                one = replace(scene, arms=(arm,))
                a = fj.run_scene(one, cf)
                b = fj.run_scene(one, cf)
                none = vf.run_vector_scene(one, cf)
                zero = vf.run_vector_scene(one, cf, VectorSource(jy=1.0, y_field="zero"))
                tiny = vf.run_vector_scene(one, cf, VectorSource(jx=1.0, jy=1e-7, y_field="same"))
                below = vf.run_vector_scene(one, cf, VectorSource(jx=1.0, jy=1e-9, y_field="same"))
                turned = vf.run_vector_scene(one, cf, VectorSource(jx=SQ, jy=SQ))
                planted_y = vf.run_vector_scene(one, cf, VectorSource(jy=1.0, y_field="same"))
                mapped = vf.run_vector_scene(one, cf, VectorSource(jones="map"))
                peak = float(np.max(a.intensity))
                rows.append(
                    {
                        "scene": title,
                        "arm": " ".join(arm.signature),
                        "reflections": vf.arm_jones(one, arm).reflections,
                        "scalar_repeats": bool(np.array_equal(a.intensity, b.intensity)),
                        "y_none_bits": bool(np.array_equal(a.intensity, none.intensity)),
                        "y_zero_bits": bool(np.array_equal(a.intensity, zero.intensity)),
                        "replays_scalar_none_zero": [a.n_replays, none.n_replays, zero.n_replays],
                        "planted_y_1e-7_differs_px": int(np.count_nonzero(tiny.intensity != a.intensity)),
                        "planted_y_1e-9_differs_px": int(np.count_nonzero(below.intensity != a.intensity)),
                        "planted_y_same_differs_px": int(np.count_nonzero(planted_y.intensity != a.intensity)),
                        "y45_one_rel_l2": mt.rel_l2(turned.intensity, a.intensity),
                        "y45_one_max_abs_over_peak": float(np.max(np.abs(turned.intensity - a.intensity)) / peak),
                        "map_bits": bool(np.array_equal(a.intensity, mapped.intensity)),
                        "map_rel_l2": mt.rel_l2(mapped.intensity, a.intensity),
                    }
                )
        scene = lens_arm_scene(60.0, 10.0)
        cf = JobConfig(field_n=256, det_n=128, m=(1, 1), surface_model="ray", promote=False)
        a = fj.run_scene(scene, cf)
        mapped = vf.run_vector_scene(scene, cf, VectorSource(jones="map"))
        lit = a.intensity >= 1e-3 * float(a.intensity.max())
        extra = {
            "lens_arm_map_bits": bool(np.array_equal(a.intensity, mapped.intensity)),
            "lens_arm_map_rel_l2": mt.rel_l2(mapped.intensity, a.intensity),
            "lens_arm_map_max_rel_on_lit": float(np.max(np.abs(mapped.intensity / a.intensity - 1.0)[lit])),
        }
    return {"rows": rows, "lens_arm": extra}


# --- four real mirror steps ------------------------------------------------------------------------------------------


def check_fourstep() -> dict:
    out: dict = {}
    d_s = bs.d_for_u_um(0.5, 0.2)
    step_s = bs.LED_UM / 4.0
    d_ts, dt_ts = 133.0, bs.delta_t_for_opd_mm(4.0, 133.0)
    step_ts = bs.LED_UM / 8.0 * 1e-3
    near = JobConfig(field_n=128, det_n=128, surface_model="straight")
    broad = JobConfig(field_n=128, det_n=128, levels=LEVELS_EXTENT, n_env=3, surface_model="straight")
    hwp = VectorSource(inserts={1: (("BS2:T", half_wave(math.pi / 4.0)),)})

    def four(scene_at, config, source):
        sums = []
        for k in range(4):
            scene = scene_at(k - 1.5)
            res = fj.run_scene(scene, config) if source is None else vf.run_vector_scene(scene, config, source)
            sums.append(float(np.sum(res.intensity)))
        return float(mt.four_step(*sums).v), sums

    with common.cpu_slots(1):
        v, _ = four(lambda k: bs.s_s(d_s + k * step_s), near, None)
        v_orth, sums_orth = four(lambda k: bs.s_s(d_s + k * step_s), near, hwp)
        refs = []
        for k in range(4):
            d = d_s + (k - 1.5) * step_s
            mom = ref.ss_moments(ref.SSScene(d=d * 1e-3), 200, 64)
            refs.append(float(np.sum(mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))))
        out["S-S"] = {
            "V_four_job": v,
            "V_four_ref": float(mt.four_step(*refs).v),
            "V_orth_job": v_orth,
            "orth_power_spread_rel": float((max(sums_orth) - min(sums_orth)) / np.mean(sums_orth)),
        }
        v, _ = four(lambda k: bs.s_ts(d_ts, dt_ts + k * step_ts), broad, None)
        v_orth, sums_orth = four(lambda k: bs.s_ts(d_ts, dt_ts + k * step_ts), broad, hwp)
        o = math.exp(-((d_ts * 1e-3) ** 2) / (2.0 * 2.0**2))
        i_ref = []
        for k in range(4):
            delta = 4.0 + (k - 1.5) * bs.LED_UM / 4.0
            i_ref.append(1.0 + o * gamma_ts(delta, d_ts).real)
        out["S-TS"] = {
            "V_four_job": v,
            "V_four_ref_dense": float(mt.four_step(*i_ref).v),
            "V_area_ref_at_frame_times_O": v_ts(4.0, d_ts) * o,
            "V_orth_job": v_orth,
            "orth_power_spread_rel": float((max(sums_orth) - min(sums_orth)) / np.mean(sums_orth)),
        }
    return out


# --- D2 and the two ports --------------------------------------------------------------------------------------------


def check_ports() -> dict:
    rows = []
    near = JobConfig(field_n=128, det_n=128, surface_model="straight")
    broad = JobConfig(field_n=128, det_n=128, levels=LEVELS_EXTENT, n_env=3, surface_model="straight")
    with common.cpu_slots(1):
        for title, scene, config in (
            ("S-S u=0.5", bs.s_s(132.5), near),
            ("S-TS d=133 opd=4", bs.s_ts(133.0, 0.0645), broad),
        ):
            d2 = replace(scene, detectors=(scene.detectors[1], scene.detectors[0]))
            s1, s2 = fj.run_scene(scene, config), fj.run_scene(d2, config)
            arms2 = d2.arms_at("D2")
            for label, state in (("x", (1.0, 0.0)), ("y (s)", (0.0, 1.0)), ("45", (SQ, SQ))):
                st = np.asarray(state, dtype=complex)
                source = VectorSource(jx=state[0], jy=state[1])
                o1 = vf.with_output_jones(s1, scene, source)
                o2 = vf.with_output_jones(s2, d2, source)
                ov2 = complex(np.vdot(my_chain(d2, arms2[1], [], st), my_chain(d2, arms2[0], [], st)))
                arms = float(np.sum(o1.arm_intensity) + np.sum(o2.arm_intensity))
                rows.append(
                    {
                        "scene": title,
                        "state": label,
                        "reflections_D2": [vf.arm_jones(d2, a).reflections for a in arms2],
                        "my_overlap_D2": ov2.real,
                        "D2_rel_l2_to_scalar": mt.rel_l2(o2.intensity, s2.intensity),
                        "power_balance": abs(float(np.sum(o1.intensity)) + float(np.sum(o2.intensity)) - arms) / arms,
                        "V_D1": mt.v_mutual(o1.mutual[(0, 1)], *o1.arm_intensity),
                        "V_D2": mt.v_mutual(o2.mutual[(0, 1)], *o2.arm_intensity),
                    }
                )
    return {"rows": rows}


# --- my basis against the pipeline's frame ---------------------------------------------------------------------------


def check_frames() -> dict:
    rows = []
    for name, scene in (("S-S", bs.s_s(132.5)), ("S-TS", bs.s_ts(133.0, 0.0645))):
        for port in (0, 1):
            sc = replace(scene, detectors=(scene.detectors[port], scene.detectors[1 - port]))
            for model in ("straight", "ray"):
                plan = fj.plan_job(sc, JobConfig(field_n=128, det_n=128, m=(3, 3), surface_model=model))
                arms = sc.arms_at(sc.detector.id)
                worst = 0.0
                for k, arm in enumerate(arms):
                    d = np.asarray(sc.source.direction, dtype=float)
                    ex = np.asarray(sc.source.x_axis, dtype=float)
                    for token in arm.path[:-1]:
                        part_id, _, event = token.partition(":")
                        if event == "R":
                            n = ref.unit(sc.part(part_id).normal)
                            d = ref.reflect(d, n)
                            ex = ref.reflect(ex, n)
                    ey = np.cross(d, ex)
                    frame = np.asarray(plan.centre_arms[k].field.frame.matrix, dtype=float)
                    worst = max(
                        worst,
                        float(np.max(np.abs(frame[:3, 0] - ex))),
                        float(np.max(np.abs(frame[:3, 1] - ey))),
                        float(np.max(np.abs(frame[:3, 2] - d))),
                    )
                rows.append({"scene": name, "port": sc.detector.id, "model": model, "my_basis_vs_frame": worst})
    return {"rows": rows}


# --- the census: rows on garbage fields ------------------------------------------------------------------------------


def check_census() -> dict:
    """Random maps in place of the job's: a row that still reads 1e-16 cannot see a field; it reads the chain only."""
    scene = bs.s_s(132.5)
    d2_scene = replace(scene, detectors=(scene.detectors[1], scene.detectors[0]))
    config = JobConfig(field_n=128, det_n=64, m=(3, 3), surface_model="straight")
    good = fj.run_scene(scene, config)
    good2 = fj.run_scene(d2_scene, config)
    rng = np.random.default_rng(1)

    def garbage(result):
        shape = result.intensity.shape
        arms = tuple(rng.random(shape) for _ in result.arm_intensity)
        mutual = {k: rng.normal(size=shape) + 1j * rng.normal(size=shape) for k in result.mutual}
        return replace(result, arm_intensity=arms, mutual=mutual)

    bad, bad2 = garbage(good), garbage(good2)
    hwp90 = {1: (("BS2:T", half_wave(math.pi / 4.0)),)}
    circular = {0: (("BS2:R", quarter_wave(math.pi / 4.0)),), 1: (("BS2:T", quarter_wave(-math.pi / 4.0)),)}

    def row(result, result2) -> dict:
        out: dict = {}
        out["two_arm_rel_l2 (x, y, 45)"] = max(
            mt.rel_l2(vf.with_output_jones(result, scene, VectorSource(jx=x, jy=y)).intensity, result.intensity)
            for x, y in ((1.0, 0.0), (0.0, 1.0), (SQ, SQ))
        )
        orth = vf.with_output_jones(result, scene, VectorSource(inserts=hwp90))
        out["orthogonal V, HWP"] = mt.v_mutual(orth.mutual[(0, 1)], *orth.arm_intensity)
        orth = vf.with_output_jones(result, scene, VectorSource(inserts=circular))
        out["orthogonal V, circular"] = mt.v_mutual(orth.mutual[(0, 1)], *orth.arm_intensity)
        out["arm power after lossless insert"] = max(
            mt.rel_l2(a, b) for a, b in zip(orth.arm_intensity, result.arm_intensity, strict=True)
        )
        base = mt.v_mutual(result.mutual[(0, 1)], *result.arm_intensity)
        dev = 0.0
        for deg in (30.0, 60.0, 85.0, 89.0, 89.9):
            got = vf.with_output_jones(
                result, scene, VectorSource(inserts={1: (("BS2:T", half_wave(math.radians(deg) / 2.0)),)})
            )
            expected = math.cos(math.radians(deg))
            dev = max(dev, abs(mt.v_mutual(got.mutual[(0, 1)], *got.arm_intensity) / base - expected) / expected)
        out["V = |cos|·V_s, rel dev"] = dev
        out["45 one route vs scalar rel L2"] = mt.rel_l2(
            vf.with_output_jones(result, scene, VectorSource(jx=SQ, jy=SQ)).intensity, result.intensity
        )
        out["D2 vector vs scalar rel L2"] = max(
            mt.rel_l2(vf.with_output_jones(result2, d2_scene, VectorSource(jx=x, jy=y)).intensity, result2.intensity)
            for x, y in ((1.0, 0.0), (0.0, 1.0), (SQ, SQ))
        )
        arms = float(np.sum(result.arm_intensity) + np.sum(result2.arm_intensity))
        out["two-port balance (can see a field)"] = (
            abs(float(np.sum(result.intensity)) + float(np.sum(result2.intensity)) - arms) / arms
        )
        return out

    return {"on_the_job": row(good, good2), "on_garbage": row(bad, bad2)}


# --- the map route on two arms, one with a lens -----------------------------------------------------------------------


def two_map_scene(f2: float) -> bs.Scene:
    n = ref.unit((1.0, -1.0, 0.0))
    source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=(0.0, 0.0), theta_rad=0.02)
    parts = (
        bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
        bs.Part("BS1", "splitter", (0.0, 0.0, 0.0), tuple(n), 19.0, {"R": 0.5}),
        bs.Part("L2", "lens_ideal", (50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": f2}),
        bs.Part("M_A", "mirror", (100.0, 0.0, 0.0), tuple(-n), 19.0),
        bs.Part("M_B", "mirror", (0.0, 100.0, 0.0), tuple(n), 19.0),
        bs.Part("BS2", "splitter", (100.0, 100.0, 0.0), tuple(n), 19.0, {"R": 0.5}),
    )
    det = bs.Detector("D1", (150.0, 100.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, 8.0, 128)
    arms = (
        bs._arm("COL:P", "BS1:T", "L2:P", "M_A:R", "BS2:R", "D1"),
        bs._arm("COL:P", "BS1:R", "M_B:R", "BS2:T", "D1"),
    )
    return bs.Scene("TWOMAP", {}, parts, source, (det,), 128, arms, ("mutual",))


def check_twomap() -> dict:
    """Arm A converges through a lens f2 and has a ray-by-ray vector; arm B is flat. Reference for each pixel: the ray
    of arm A landing there, the minimal rotation at the lens, then its two reflections; arm B's vector is the input."""
    rows = []
    with common.cpu_slots(1):
        for f2, state in ((400.0, (1.0, 0.0)), (400.0, (SQ, 1j * SQ)), (250.0, (0.0, 1.0)), (250.0, (SQ, SQ))):
            scene = two_map_scene(f2)
            config = JobConfig(field_n=256, det_n=128, m=(1, 1), surface_model="ray", promote=False)
            source = VectorSource(jx=state[0], jy=state[1], jones="map")
            scalar = fj.run_scene(scene, config)
            got = vf.run_vector_scene(scene, config, source)
            u_axis, v_axis = scalar.det.axes_xy()
            yy, vv = np.meshgrid(u_axis, v_axis)
            zz = -vv
            length = 50.0 + 100.0 + 50.0  # lens to D1 along arm A
            scale = 1.0 - length / f2
            hy, hz = yy / scale, zz / scale
            d1 = np.stack([np.ones_like(hy), -hy / f2, -hz / f2], axis=-1)
            d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
            d0 = np.array([1.0, 0.0, 0.0])
            x0, y0 = np.array(bs.Y, dtype=float), np.array(bs.Z, dtype=float)
            e0 = state[0] * x0 + state[1] * y0
            a_ = np.cross(d0, d1)
            c = np.sum(d0 * d1, axis=-1, keepdims=True)
            e1 = c * e0 + np.cross(a_, e0) + np.sum(a_ * e0, axis=-1, keepdims=True) * a_ / (1.0 + c)
            n = ref.unit((1.0, -1.0, 0.0))
            for _ in range(2):
                e1 = -(e1 - 2.0 * np.sum(e1 * n, axis=-1, keepdims=True) * n)
            g = np.sum(e1 * np.conj(e0), axis=-1)
            norm_a = np.sum(np.abs(e1) ** 2, axis=-1)
            lit = scalar.intensity >= 1e-3 * float(scalar.intensity.max())
            i_ref = (
                norm_a * scalar.arm_intensity[0] + scalar.arm_intensity[1] + 2.0 * np.real(g * scalar.mutual[(0, 1)])
            )
            i_chief = scalar.arm_intensity[0] + scalar.arm_intensity[1] + 2.0 * np.real(scalar.mutual[(0, 1)])
            rows.append(
                {
                    "f2": f2,
                    "state": [str(state[0]), str(state[1])],
                    "w_at_det_over_w": abs(scale),
                    "rot_max_on_lit": float(np.max(np.abs(1.0 - np.real(g))[lit])),
                    "I_rel_l2_map_vs_ref": mt.rel_l2(got.intensity, i_ref),
                    "I_rel_l2_chief_vs_ref": mt.rel_l2(i_chief, i_ref),
                    "warnings": dict(got.warnings),
                }
            )
    return {"rows": rows}


# --- y wider or narrower on the rule's M, far frame -------------------------------------------------------------------


def check_scalefar() -> dict:
    rows = []
    with common.cpu_slots(1):
        scene = bs.s_s(132.5, far=True)
        config = JobConfig(field_n=512, det_n=128, surface_model="straight")
        for scale in (0.25, 0.75, 2.0, 3.0):
            source = VectorSource(jx=0.0, jy=1.0, y_field="theta", y_theta_scale=scale)
            res = vf.run_vector_scene(scene, config, source)
            u_axis, v_axis = res.det.axes_xy()
            step = max(1, res.det.nx // 64)
            sc = ref.SSScene(d=0.1325, a=1.0, half=9.5, w=2.0 * scale)
            mom = ref.ss_maps_on(sc, u_axis[::step], v_axis[::step], 300, 30)
            ia = res.arm_intensity[0][::step, ::step]
            s = float(np.sum(ia * mom["ia"]) / np.sum(mom["ia"] ** 2))
            i_ref = s * (mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))
            v_ref = mt.v_mutual(mom["m"], mom["ia"], mom["ib"])
            v_job = mt.v_mutual(res.mutual[(0, 1)], *res.arm_intensity)
            rows.append(
                {
                    "scale": scale,
                    "m": list(res.m),
                    "I_rel_l2": mt.rel_l2(res.intensity[::step, ::step], i_ref),
                    "V_job": v_job,
                    "V_ref": v_ref,
                    "V_usage": abs(v_job - v_ref) / (0.02 * max(v_ref, 0.2)),
                    "scale_factor": s,
                    "defects": list(res.defects),
                }
            )
        near = bs.s_s(397.5)
        near_config = JobConfig(field_n=128, det_n=128, surface_model="straight")
        for scale in (3.0, 4.0):
            source = VectorSource(jx=0.0, jy=1.0, y_field="theta", y_theta_scale=scale)
            res = vf.run_vector_scene(near, near_config, source)
            u_axis, v_axis = res.det.axes_xy()
            step = max(1, res.det.nx // 64)
            mom = ref.ss_maps_on(ref.SSScene(d=0.3975, w=2.0 * scale), u_axis[::step], v_axis[::step], 200, 10)
            ia = res.arm_intensity[0][::step, ::step]
            s = float(np.sum(ia * mom["ia"]) / np.sum(mom["ia"] ** 2))
            i_ref = s * (mom["ia"] + mom["ib"] + 2.0 * np.real(mom["m"]))
            rows.append(
                {
                    "near": True,
                    "scale": scale,
                    "I_rel_l2": mt.rel_l2(res.intensity[::step, ::step], i_ref),
                    "V_job": mt.v_mutual(res.mutual[(0, 1)], *res.arm_intensity),
                    "V_ref": mt.v_mutual(mom["m"], mom["ia"], mom["ib"]),
                }
            )
    return {"rows": rows}


def check_tsfinal() -> dict:
    """All five S-TS frames at E2's final combination (N_env = 1), the dense V(delta, d), and the routes against it."""
    finals = {row["label"]: row["final"] for row in common.read_result("E2.S-TS")["params"]["cases"]}
    frames = {
        "d_um=0": (0.0, 0.0),
        "d_um=133,delta_t_mm=0.0645": (133.0, 4.0),
        "d_um=1391,delta_t_mm=0.6955": (1391.0, 0.0),
        "d_um=400,opd_um=4": (400.0, 4.0),
        "d_um=663,opd_um=2": (663.0, 2.0),
    }
    rows = []
    with common.cpu_slots(1):
        for label, (d, delta) in frames.items():
            scene = bs.s_ts(d, bs.delta_t_for_opd_mm(delta, d))
            config = config_from(finals[label])
            scalar = fj.run_scene(scene, config)
            arms = scene.arms_at(scene.detector.id)
            v_ref = v_ts(delta, d)
            v_job = mt.v_area(scalar.mutual[(0, 1)], *scalar.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0)
            inserts = {1: (("BS2:T", half_wave(math.radians(30.0))),)}
            got = vf.with_output_jones(scalar, scene, VectorSource(inserts=inserts))
            st = np.array([1.0, 0.0], dtype=complex)
            ov = abs(complex(np.vdot(my_chain(scene, arms[1], inserts[1], st), my_chain(scene, arms[0], [], st))))
            theta = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="theta"))
            same = vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="same"))
            o_x = math.exp(-((d * 1e-3) ** 2) / (2.0 * 2.0**2))
            o_y = math.exp(-((d * 1e-3) ** 2) / (2.0 * 1.5**2))
            v_two = mt.v_mutual(theta.mutual[(0, 1)], *theta.arm_intensity)
            v_two_ref = v_ref * (4.0 * o_x + 2.25 * o_y) / 6.25
            rows.append(
                {
                    "label": label,
                    "m": list(scalar.m),
                    "n_sigma": scalar.n_sigma,
                    "nodes": scalar.n_nodes,
                    "V_area_job": v_job,
                    "V_ref_dense": v_ref,
                    "usage": abs(v_job - v_ref) / (0.02 * max(v_ref, 0.2)),
                    "dpsi60_V_area_job": mt.v_area(got.mutual[(0, 1)], *got.arm_intensity, shear_mm=d * 1e-3, w_mm=2.0),
                    "dpsi60_V_ref": ov * v_ref,
                    "two_V_job": v_two,
                    "two_V_ref": v_two_ref,
                    "two_usage": abs(v_two - v_two_ref) / (0.02 * max(v_two_ref, 0.2)),
                    "two_power_ratio": float(np.sum(theta.arm_intensity[0]) / np.sum(scalar.arm_intensity[0])),
                    "same45_rel_l2": mt.rel_l2(same.intensity, scalar.intensity),
                    "replays": [scalar.n_replays, theta.n_replays],
                }
            )
    return {"rows": rows}


CHECKS = {
    "tsfinal": check_tsfinal,
    "ts": check_ts,
    "tilt": check_tilt,
    "far": check_far,
    "bits": check_bits,
    "fourstep": check_fourstep,
    "ports": check_ports,
    "frames": check_frames,
    "census": check_census,
    "twomap": check_twomap,
    "scalefar": check_scalefar,
}


def main() -> int:
    for name in sys.argv[1:] or list(CHECKS):
        print(f"=== {name}", flush=True)
        show(CHECKS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
