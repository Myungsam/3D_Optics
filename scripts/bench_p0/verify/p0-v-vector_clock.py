"""p0-v-vector: E7's clock read as a claim (plan row line 411). No job runs unless a subcommand says so; never official.

uv run python scripts/bench_p0/verify/p0-v-vector_clock.py coverage   # which final jobs the clock's gate leaves out
uv run python scripts/bench_p0/verify/p0-v-vector_clock.py logic      # verdict, controls, refusals on planted inputs
uv run python scripts/bench_p0/verify/p0-v-vector_clock.py l5control  # the doubled-replay control on an L5 job
uv run python scripts/bench_p0/verify/p0-v-vector_clock.py cost       # the routes' split on a small job, the model
uv run python scripts/bench_p0/verify/p0-v-vector_clock.py recompute  # E7.json's ratios and replay counts, recomputed
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import e7_vector as e7  # noqa: E402
import numpy as np  # noqa: E402
from e2_samples import scene_cases  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource  # noqa: E402

from optray.wave import fft as wfft  # noqa: E402
from tests.data import bench_scenes as bs  # noqa: E402

SQ = math.sqrt(0.5)


def show(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def coverage() -> dict:
    """E2's final combination per case against the clock's table and ``EXTRA_CASE``: E2's own single-thread wall. The
    gate read ``GATED_CASES`` alone until 1096bbd, which left S-S's two slowest finals out; ``clock_table`` adds each
    scene's slowest, by position in E2's rows, so the labels are held against ``scene_cases`` here too."""
    table = e7.clock_table()
    out: dict = {
        "gated_constant": {k: list(v) for k, v in e7.GATED_CASES.items()},
        "clock_table": {k: list(v) for k, v in table.items()},
        "extra": dict(e7.EXTRA_CASE),
        "scenes": {},
    }
    for name in ("S-S", "S-TS"):
        prior = common.read_result(e7.exp_name(name)) or {}
        ordered = prior.get("params", {}).get("cases", [])
        finals = {row["label"]: row for row in ordered}
        out[f"{name}_rows_align_with_scene_cases"] = [row["label"] for row in ordered] == [
            case.label for case in scene_cases(name)
        ]
        rows = []
        for case in scene_cases(name):
            row = finals.get(case.label) or {}
            final = row.get("final") or {}
            levels = final.get("levels") or []
            rows.append(
                {
                    "index": case.index,
                    "label": case.label,
                    "gated": case.index in table[name],
                    "gated_before_1096bbd": case.index in e7.GATED_CASES[name],
                    "m": row.get("m"),
                    "field": final.get("field_n"),
                    "det": final.get("det_n"),
                    "L5": "L5" in levels,
                    "e2_wall_1thread_s": row.get("wall_s"),
                }
            )
        out["scenes"][name] = rows
        timed = [r for r in rows if r["e2_wall_1thread_s"] is not None]
        if timed:
            worst = max(timed, key=lambda r: r["e2_wall_1thread_s"])
            gated = [r for r in timed if r["gated"]]
            out[f"{name}_slowest_final"] = {"label": worst["label"], "s": worst["e2_wall_1thread_s"]}
            out[f"{name}_slowest_gated"] = {
                "label": max(gated, key=lambda r: r["e2_wall_1thread_s"])["label"],
                "s": max(r["e2_wall_1thread_s"] for r in gated),
            }
    return out


# --- verdict logic on planted inputs: nothing runs, the functions read a timing table ---------------------------------


def _table(ratio_one: float, ratio_two: float, wall_scalar_ms: float = 10_000.0, *, official: bool = True) -> dict:
    def stats(factor: float) -> dict:
        samples = [wall_scalar_ms * factor] * 3
        return {
            "wall_ms": samples,
            "cpu_ms": samples,
            "wall_median_ratio": factor,
            "wall_max_ratio": factor,
            "cpu_median_ratio": factor,
            "cpu_max_ratio": factor,
        }

    case = {
        "scene": "S-S",
        "label": "d_um=0",
        "rounds": 3,
        "routes": {"scalar": stats(1.0), "one": stats(ratio_one), "two": stats(ratio_two)},
        "grids": "E2 최종 조합",
    }
    double = {"scene": "S-S", "label": "x", "rounds": 2, "routes": {"scalar": stats(1.0), "double": stats(3.5)}}
    return {"official": official, "cases": [case], "extras": [double]}


def logic() -> dict:
    out: dict = {}
    # limits trip at the row's numbers
    for one, two, wall, expect in (
        (1.19, 2.19, 10_000.0, True),
        (1.21, 2.19, 10_000.0, False),
        (1.19, 2.21, 10_000.0, False),
        (1.0, 2.0, 40_000.0, False),  # two = 80 s
    ):
        crit = e7.timing_criteria(_table(one, two, wall))
        ok = all(c.passed for c in crit)
        out[f"one={one},two={two},wall={wall / 1e3:g}s"] = {
            "passed": ok,
            "expected": expect,
            "as_expected": ok == expect,
        }
    # a case with one route's max high and median low: max/max must decide
    table = _table(1.0, 2.0)
    table["cases"][0]["routes"]["one"]["wall_max_ratio"] = 1.3
    out["max_over_max_decides"] = not all(c.passed for c in e7.timing_criteria(table))
    # stale accuracy: refused rows
    kept = (common.read_result("E7") or {}).get("params", {}).get("accuracy") or {}
    out["stale_rows_in_E7.json_now"] = len(e7.accuracy_on_rule_grids(kept))
    # the rows the refusal does not look at
    out["accuracy_sections"] = {k: ("grids" in (v[0] if isinstance(v, list) and v else {})) for k, v in kept.items()}
    # the control over two = 1.0 (route not replaying): must fail
    table = _table(1.0, 1.0)
    out["control_two_read_at_1.0"] = [c["ok"] for c in e7.timing_controls(table)]
    # official without a final: refuses
    e7.common.official, saved = (lambda: True), e7.common.official
    try:
        missing = []
        for name in ("S-S", "S-TS"):
            for case in [scene_cases(name)[i] for i in e7.clock_table()[name]]:
                try:
                    e7.case_config(name, case)
                except SystemExit as e:
                    missing.append(str(e))
        out["official_refuses_without_final"] = missing
    finally:
        e7.common.official = saved
    return out


def l5control() -> dict:
    """The clock's control ``double`` replays each component twice. On L5 the job never reaches that code."""
    scene = bs.s_s(2199.5, far=True)
    levels = frozenset({"L2", "L4", "L5"})
    config = JobConfig(field_n=512, det_n=128, m=(15, 5), levels=levels, surface_model="straight")
    near_scene = bs.s_s(1457.5)
    near = JobConfig(field_n=128, det_n=256, m=(15, 5), surface_model="straight")
    both = {"jx": SQ, "jy": SQ, "y_field": "theta"}
    rows = {}
    with common.cpu_slots(1):
        for title, sc, cf in (("L5 far", scene, config), ("no L5 near", near_scene, near)):
            times: dict[str, list[float]] = {"scalar": [], "two": [], "double": []}
            replays: dict[str, int] = {}
            for k in range(3):
                for route in e7._rotated(("scalar", "two", "double"), k):
                    source = {
                        "scalar": None,
                        "two": VectorSource(**both),
                        "double": VectorSource(**both, defect="double_replay"),
                    }[route]
                    start = time.process_time()
                    result = fj.run_scene(sc, cf) if source is None else vf.run_vector_scene(sc, cf, source)
                    times[route].append(time.process_time() - start)
                    replays[route] = result.n_replays
            med = {route: float(np.median(v)) for route, v in times.items()}
            rows[title] = {
                "cpu_s_median": med,
                "two_over_scalar": med["two"] / med["scalar"],
                "double_over_scalar": med["double"] / med["scalar"],
                "n_replays": replays,
                "control_limit": e7.LIMIT_TWO,
                "control_would_pass": med["double"] / med["scalar"] > e7.LIMIT_TWO,
            }
    return rows


def cost() -> dict:
    """The model behind the ratios: two = (fixed + 2 x variable) / (fixed + variable), on one small frame per scene."""
    frames = (
        ("S-S u=0 final grid", bs.s_s(0.0), JobConfig(field_n=128, det_n=256, surface_model="straight")),
        ("S-S u=5.5 final grid", bs.s_s(1457.5), JobConfig(field_n=128, det_n=256, surface_model="straight")),
        (
            "S-TS d=133 opd=4 rule grid",
            bs.s_ts(133.0, 0.0645),
            JobConfig(field_n=128, det_n=256, surface_model="straight", n_env=3, levels=e7.LEVELS_EXTENT),
        ),
    )
    out = {}
    with common.cpu_slots(1):
        for title, scene, config in frames:
            rows: dict[str, dict] = {}
            for route, source in (
                ("scalar", None),
                ("one", VectorSource()),
                ("two", VectorSource(jx=SQ, jy=SQ, y_field="theta")),
                (
                    "two_cross",
                    VectorSource(jx=SQ, jy=SQ, y_field="theta", inserts={1: (("BS2:T", vf.half_wave(0.39)),)}),
                ),
                ("emitter", VectorSource(jones="emitter")),
                ("map", VectorSource(jones="map")),
            ):
                samples, last = [], None
                for _ in range(3):
                    start = time.process_time()
                    last = fj.run_scene(scene, config) if source is None else vf.run_vector_scene(scene, config, source)
                    samples.append(time.process_time() - start)
                rows[route] = {
                    "cpu_s": float(np.median(samples)),
                    "split": {k: round(v, 3) for k, v in last.seconds.items()},
                    "n_replays": last.n_replays,
                }
            base = rows["scalar"]["cpu_s"]
            for row in rows.values():
                row["ratio"] = row["cpu_s"] / base
            split = rows["scalar"]["split"]
            variable = sum(split.get(k, 0.0) for k in ("input", "replay", "compose", "lut", "l5"))
            total = split.get("total", base)
            rows["model_two"] = {
                "variable_s": variable,
                "total_s": total,
                "predicted": (total + variable) / total,
            }
            out[title] = rows
    return out


def recompute() -> dict:
    """The ratio rows of E7.json from its own samples, and the replay counts the routes must have."""
    result = common.read_result("E7")
    clock = result["params"]["clock"]
    rows = {(c["name"], c["case"]): c for c in result["criteria"]}
    out = []
    for case in clock["cases"]:
        where = f"{case['scene']} {case['label']}" + (f", {case['grids']}" if case.get("corner") else "")
        base = case["routes"]["scalar"]
        row = {"where": where, "rounds": case["rounds"], "scalar_replays": base["n_replays"]}
        for route, title in (("one", "전파 1회 + Jones / 스칼라"), ("two", "2 replay / 스칼라")):
            st = case["routes"][route]
            cpu, cpu0 = np.array(st["cpu_ms"]), np.array(base["cpu_ms"])
            wall, wall0 = np.array(st["wall_ms"]), np.array(base["wall_ms"])
            mine = max(np.median(cpu) / np.median(cpu0), cpu.max() / cpu0.max())
            row[route] = {
                "theirs": rows[(title, where)]["value"],
                "mine": float(mine),
                "wall_median": float(np.median(wall) / np.median(wall0)),
                "wall_max": float(wall.max() / wall0.max()),
                "n_replays": st["n_replays"],
            }
        out.append(row)
    return {
        "rows": out,
        "ratio_mismatches": sum(abs(r[k]["theirs"] - r[k]["mine"]) > 1e-9 for r in out for k in ("one", "two")),
        "wall_max_over_limit_in_a_cpu_read_row": [r["where"] for r in out if r["two"]["wall_max"] > e7.LIMIT_TWO],
    }


class _NoCheckpoint:
    """``run_controls`` with nothing cached and nothing written."""

    def get(self, _key):
        return None

    def put(self, _key, value):
        return value


def controls() -> dict:
    with common.cpu_slots(1):
        rows = e7.run_controls(_NoCheckpoint())
    return {"rows": rows, "all_ok": all(r["ok"] for r in rows)}


def factor() -> dict:
    """The off-diagonal Jones products a chain's rounding leaves, by mirror count, against the skip threshold."""
    rng = np.random.default_rng(3)
    source = bs.Source("led", (-1.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, emitter_mm=(0.0, 0.0), theta_rad=0.02)
    det = bs.Detector("D", (1000.0, 0.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, 5.0, 64)
    out = {"FACTOR_ZERO": vf.FACTOR_ZERO, "row_scenes": {}, "same_chain_twice_max_offdiag": {}}
    for name, scene in (("S-S", bs.s_s(132.5)), ("S-TS", bs.s_ts(133.0, 0.0645))):
        arms = scene.arms_at(scene.detector.id)
        source_v = VectorSource(jx=SQ, jy=SQ, y_field="same")
        _, _, tables = vf.arm_tables([vf.arm_jones(scene, a) for a in arms], source_v)
        table = tables[(0, 1)]
        out["row_scenes"][name] = {"offdiag": max(abs(table[0, 1]), abs(table[1, 0])), "diag": abs(table[0, 0])}
    for n in (2, 6, 13, 30, 60):
        worst = 0.0
        for _ in range(50):
            normals = [tuple(rng.normal(size=3)) for _ in range(n)]
            parts = tuple(bs.Part(f"M{i}", "mirror", (float(i), 0.0, 0.0), normals[i], 10.0) for i in range(n))
            arm = bs.Arm("D", (), (*(f"M{i}:R" for i in range(n)), "D"))
            scene = bs.Scene("rand", {}, parts, source, (det,), 64, (arm,), ())
            j = vf.arm_jones(scene, arm)
            a, b = j.vector((1.0, 0.0)), j.vector((0.0, 1.0))
            worst = max(worst, abs(complex(np.vdot(b, a))))
        out["same_chain_twice_max_offdiag"][str(n)] = worst
    return out


def double_probe() -> dict:
    """The clock's second control reads ``double``/scalar against ×2.2 on ``EXTRA_CASE``. On a final grid the job is
    small and much of it is not per emitter, so the ratio may not reach 2.2 though the planted defect is there. The real
    budget of 4 threads and no slot (each job well under 20 s): a provisional reading of what the drain will see, and
    the split that says where the ratio goes as the emitter part speeds up."""
    frames = (
        ("S-S d=1457.5 final", bs.s_s(1457.5), JobConfig(field_n=128, det_n=256, surface_model="straight")),
        (
            "S-TS d=133 opd=4 lane's final",
            bs.s_ts(133.0, 0.0645),
            JobConfig(field_n=128, det_n=256, levels=e7.LEVELS_EXTENT, n_env=1, surface_model="straight"),
        ),
    )
    both = {"jx": SQ, "jy": SQ, "y_field": "theta"}
    routes = {
        "scalar": None,
        "one": VectorSource(),
        "two": VectorSource(**both),
        "double": VectorSource(**both, defect="double_replay"),
    }
    out: dict = {}
    for title, scene, config in frames:
        wall: dict[str, list[float]] = {r: [] for r in routes}
        splits: dict[str, dict] = {}
        for k in range(3):
            for route in e7._rotated(tuple(routes), k):
                source = routes[route]
                wfft.clear_caches()
                start = time.perf_counter()
                result = fj.run_scene(scene, config) if source is None else vf.run_vector_scene(scene, config, source)
                wall[route].append(time.perf_counter() - start)
                splits[route] = dict(result.seconds)
        med = {r: float(np.median(v)) for r, v in wall.items()}
        row = {
            "threads": wfft.fft_threads(),
            "wall_s": {r: [round(x, 3) for x in v] for r, v in wall.items()},
            "median_ratio": {r: med[r] / med["scalar"] for r in routes},
            "max_ratio": {r: max(wall[r]) / max(wall["scalar"]) for r in routes},
            "split_scalar": {k: round(v, 3) for k, v in splits["scalar"].items()},
            "split_double": {k: round(v, 3) for k, v in splits["double"].items()},
        }
        per = ("input", "replay", "compose", "lut", "trace", "l5", "jones")
        for route in ("scalar", "double"):
            total_thread_s = sum(splits[route].get(k, 0.0) for k in per)
            row[f"{route}_per_emitter_thread_s"] = round(total_thread_s, 3)
        fixed = max(0.0, splits["scalar"]["total"] - row["scalar_per_emitter_thread_s"] / wfft.fft_threads())
        row["fixed_s_estimate"] = round(fixed, 3)
        row["ratio_if_emitter_part_scales"] = {
            str(speedup): (fixed + row["double_per_emitter_thread_s"] / speedup)
            / (fixed + row["scalar_per_emitter_thread_s"] / speedup)
            for speedup in (1.0, 2.0, 3.0, 4.0)
        }
        row["control_limit"] = e7.LIMIT_TWO
        out[title] = row
    return out


def repro() -> dict:
    """The accuracy rows that do not depend on E2's final grids, run again from the lane's own row functions at this
    commit and held against E7.json: a number that does not come back would mean the result is not this code's."""
    kept = common.read_result("E7")["params"]["accuracy"]
    out: dict = {}
    with common.cpu_slots(1):
        keys = ("i_rel_l2", "plain_vs_pair_rel_l2", "v_max_abs_err", "v_literal_max")
        sources = {
            "Δψ = 0°": VectorSource(inserts=e7.hwp_arm_b(0.0)),
            "Δψ = 30°": VectorSource(inserts=e7.hwp_arm_b(30.0)),
            "Δψ = 90°": VectorSource(inserts=e7.hwp_arm_b(90.0)),
            "원편광 쌍": VectorSource(inserts=e7.CIRCULAR_PAIR),
            "2 replay, theta": VectorSource(jx=SQ, jy=SQ, y_field="theta"),
        }
        for name in ("S-S", "S-TS"):
            case = scene_cases(name)[1]
            worst = {k: 0.0 for k in keys}
            mine = []
            for title, source in sources.items():
                row = e7.literal_row(name, case, title, source)
                mine.append(row)
                theirs = next(r for r in kept["literal"] if r["scene"] == name and r["source"] == title)
                for k in keys:
                    worst[k] = max(worst[k], abs(row[k] - theirs[k]))
            out[f"literal {name}: max |mine - E7.json|"] = worst
            out[f"literal {name}: i_rel_l2, v_max_abs_err, v_literal_max"] = [
                [r["i_rel_l2"], r["v_max_abs_err"], r["v_literal_max"]] for r in mine
            ]
        rows = e7.parity_rows()
        out["parity"] = [[r["mirrors"], r["conductor_max_abs"]] for r in rows]
        frames = e7.frame_rows()
        out["frames: max |mine - E7.json|"] = max(
            abs(a["frame_max_abs"] - b["frame_max_abs"]) for a, b in zip(frames, kept["frames"], strict=True)
        )
        tilt = [e7.tilt_row(False)]
        out["tilt a=0.2: mine, E7.json"] = [tilt[0]["rel_dev"], kept["tilt"][0]["rel_dev"]]
        port = e7.port_row("S-S", 1)
        theirs = next(r for r in kept["ports"] if r["scene"] == "S-S")
        out["port S-S balance: mine, E7.json"] = [
            port["states"]["45°"]["power_balance"],
            theirs["states"]["45°"]["power_balance"],
        ]
        two = e7.two_replay_row(
            "S-S", scene_cases("S-S")[1], JobConfig(field_n=128, det_n=128, surface_model="straight")
        )
        out["two_replay S-S on 128 grid (E7.json: rule grid)"] = {
            k: two[k]
            for k in (
                "same_45_rel_l2",
                "one_45_rel_l2",
                "zero_arm_bits",
                "zero_mutual_rel_l2",
                "cross_rel_l2",
                "theta_vs_two_scalars_rel_l2",
                "theta_mutual_rel_l2",
                "theta_vs_scalar_rel_l2",
            )
        }
        out["two_replay orthogonal"] = two["orthogonal"]
    return out


CHECKS = {
    "double": double_probe,
    "repro": repro,
    "coverage": coverage,
    "logic": logic,
    "l5control": l5control,
    "cost": cost,
    "recompute": recompute,
    "controls": controls,
    "factor": factor,
}


def main() -> int:
    for name in sys.argv[1:] or ["coverage", "logic"]:
        print(f"=== {name}", flush=True)
        show(CHECKS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
