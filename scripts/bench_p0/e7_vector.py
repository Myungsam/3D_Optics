"""E7: what polarization costs on the fringe job. Plan row line 411, §3.5, §6.8; lane sheet row p0-vector.

Re-run from a clean checkout, no other input::

    uv run python scripts/bench_p0/e7_vector.py             # accuracy and controls, then the provisional clock
    uv run python scripts/bench_p0/e7_vector.py --accuracy  # accuracy and controls, keeping the clock it finds
    uv run python scripts/bench_p0/e7_vector.py --timing    # the clock, keeping the accuracy it finds

``OPTRAY_BENCH_QUICK=1`` is a smoke test. ``run_all.py --timed`` (the lead's drain) runs this file with no argument:
under ``OPTRAY_BENCH_OFFICIAL=1`` only the clock runs and the accuracy part of the ``E7.json`` it finds stays.
Accuracy and provisional samples resume from checkpoints; official samples never do.

The job is ``proto/vector_field.py``. Its module docstring holds the physics and the routes.

Grids
    ``case_config``: the E2 lane's final combination for that case when ``results/E2.<scene>.json`` holds one, so the
    drain measures on what E2 settled, and an official run refuses a case with none. Otherwise the driver's rule-chosen
    grids: the scene's field and detector, M and N_σ from the rules, the straightened mirror path, and for S-TS
    N_env = 3 with L1′ and L3 (``scan_config``'s choice). Every case records which it got (``grids``).

The clock (``run_timing``)
    ``timed_section``, cold, round robin with the order turned each round, one warm-up apart. Gated on
    ``clock_table``, small to large per scene: **scalar** (``fringe_job.run_scene``), **one** propagation + Jones at
    the output, **two** replays (y with an emission half angle 0.75 θ, so x and y differ, plan line 298). Limits:
    ×1.2, ×2.2 on the larger of median/median and max/max, each vector route ≤ 60 s (worst sample; the row's last
    column: over it the user decides). Official: 5 rounds, 2 once the scalar alone is past 60 s, where more rounds
    cannot change the answer. Provisional: 3 rounds (2 and 1 on the two far cases), and the ratio reads CPU time,
    because the wall clock of one thread among 30 lanes holds their load. Provisional runs add ``GRID_CORNERS``: the
    ratio moves with the job's split (fixed cost, replay, compose, LUT), so the limits are read at the ends of E2's
    grid ladder too, compose-heavy, L0 and L5 included, before the drain has E2's final grids. **Every row records the
    combination it measured** (``config``, ``grids``, ``notes_ko``); a final combination that takes L5 is measured on
    L5 by the same routes, which is what the drain does on its own reading ``case_config``.

    Not gated, on one mid case per scene (``params.clock.extras``): ``emitter`` (the factor per emitter), ``map`` (a
    64² fan and a factor per pixel per emitter, the plan's route for a non-uniform element), ``two_cross`` (an arm
    that mixes x and y, so four pair terms instead of two). ``double`` is the clock's control: each component replayed
    and evaluated twice.

Accuracy (``run_accuracy``), each with its own limit
    - Single arm, x alone: intensity bit-identical to scalar with y ``None`` and with a 0 y field (``bits``), scalar
      against itself first; each arm of each scene, 2 and 6 reflections, on the straightened path and through
      ``surface_op.ray``.
    - Two arms under x, y (s on the MZ's mirrors) and 45° input: rel L2 to scalar ≤ 1e-3, AC-42 (``v_cases``).
    - Orthogonal V ≤ 1e-3 on frames where the scalar V is well above it (``V_NOT_VACUOUS``, half-integer u, never a
      sinc zero): linear x, linear y, circular pair. **That number is rounding by construction**, so around it: the
      sweep ``V = |cos Δψ|·V_scalar`` ±2 % up to 89.9°, where it sits above the limit (§6.8); arm power kept, or V = 0
      could mean a lost arm; a real emitter-tilt route that gives a true small number against ``⟨α_x²⟩``; two replays,
      where it is a difference of two propagated maps; V from intensities alone, by the literal 3-D sum and by four
      real mirror steps.
    - ``literal``: ``Σ_c |Σ_a E_{a,c}|²`` against the pair form per emitter and wavelength.
    - ``two_replay``: 45° input against scalar ≤ 1e-6 (AC-42), a mixing arm against one propagation, ``theta`` against
      two separate scalar runs at their two half angles.
    - ``frames``: the chain against the pipeline's ``Field.frame``, and against a conductor product written apart from
      it, at both ports.
    - ``ports``: D2, whose arms are odd (1 and 3, 5 and 7): against scalar, and the interference terms of the two
      ports cancelling in power. ``rule_y``: whether the y component's narrower beam changes the rule's M.

Negative controls (``run_controls``, the clock's in ``timing_controls``)
    Each runs the same estimator as the real row. Bugs that leave V alone on these scenes are the point: a dropped
    pair factor (caught by the orthogonal limit), a missing conjugate (linear passes, the circular pair catches it), a
    wrong sign of the retardance (V the same, the fringe phase against a real path delay catches it), ``+reflect`` at
    a mirror (S-S and S-TS see nothing, both arms being even: the conductor check on 1, 2 and 3 mirrors catches it),
    an arm's power lost (V = 0, the arm power row catches it), y replaying x's amplitude, a skipped replay, an angle
    off by 0.1°, the literal form's rounding (the bit test sees it). Clock: the two-replay route against ×1.2, doubled
    replays against ×2.2.

Not checked (also in ``checked_range``): an odd difference of reflections in a job (no scene has one: chain level
only; D2's arms differ by 2), a non-uniform element (the map route runs on S-S and S-TS, where the map is constant),
the plan's matching by ray direction past the defining plane, ``jones_map_degenerate`` in a job, a waveplate's
dispersion, a polarizer or Fresnel coefficients, three arms, a laser source.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import common
import numpy as np
from e2_samples import (
    BRUTE_LEVELS,
    LEVELS_EXTENT,
    Case,
    Maps,
    config_from,
    exp_name,
    reference_maps,
    scene_cases,
    score,
)
from proto import compose as cmp
from proto import fringe_job as fj
from proto import metrics as mt
from proto import references as rf
from proto import vector_field as vf
from proto.fringe_job import FringeResult, JobConfig
from proto.vector_field import VectorSource, half_wave, quarter_wave

from optray.wave import fft as wfft
from tests._infra import locks
from tests.data import bench_scenes as bs

REV = "e7-2"  # goes in every checkpoint key: a change to the numbers must change this
EXP = "E7"
LIMIT_ONE = 1.2
LIMIT_TWO = 2.2
LIMIT_S = 60.0
LIMIT_ORTH_V = 1e-3
LIMIT_COS_REL = 0.02  # §6.8
LIMIT_45 = 1e-6  # AC-42
LIMIT_TWO_ARM = 1e-3  # AC-42
LIMIT_I = 5e-3  # E2's limit against brute force
TOL_BASIS = 1e-12  # this lane's: two chains of the same products differ by rounding only
TOL_ARM_POWER = 1e-12  # this lane's: a lossless insert multiplies by 1 up to rounding
TOL_LITERAL = 1e-8  # this lane's: the rounding of k·L ≈ 4e6 rad in two forms of one sum
TOL_TILT_REL = 0.05  # this lane's: V_orth with tilt against the mean of α_x² over the emitters
TOL_CROSS = 1e-6  # as AC-42's 45° row: two replays of one amplitude against one propagation
TOL_BALANCE = 1e-6  # this lane's: the two ports' interference terms cancel in power, on a lossless splitter
V_NOT_VACUOUS = 0.02  # an orthogonal frame's scalar V must be this far above the limit
ANGLE_OFF_DEG = 0.1
DELTAS_DEG = (0.0, 30.0, 60.0, 85.0, 89.0, 89.9, 90.0)
SQRT_HALF = math.sqrt(0.5)
TOKEN_A, TOKEN_B = "BS2:R", "BS2:T"  # the last token of each arm at D1: both behind an even number of reflections
GATED_ROUTES = ("scalar", "one", "two")
EXTRA_ROUTES = ("scalar", "emitter", "map", "two_cross", "double")
GATED_CASES = {"S-S": (0, 3, 5, 8), "S-TS": (0, 1, 2)}
EXTRA_CASE = {"S-S": 3, "S-TS": 1}
V_CASES = {"S-S": (0, 1, 2, 3, 4, 6), "S-TS": (0, 1, 3)}
BIT_CASES = {"S-S": (2, 5), "S-TS": (1,)}
ROUNDS_OFFICIAL = 5
ROUNDS_PROVISIONAL = {"S-S": {5: 2, 6: 1, 7: 1, 8: 1}}  # far cases: minutes per job; the drain repeats them
ROUNDS_DEFAULT = 3
ROUNDS_OVER_LIMIT = 2
ROUNDS_EXTRA = 2
GRID_CORNERS = (  # scene, case index, field, detector, N_env (None: L0, each wavelength built, or monochromatic), L5
    ("S-S", 2, 128, 256, None, False),
    ("S-S", 2, 128, 1024, None, False),
    ("S-TS", 1, 128, 256, 1, False),
    ("S-TS", 1, 128, 256, None, False),
    ("S-TS", 1, 256, 1024, 3, False),
    ("S-S", 5, 512, 256, None, True),  # p0-samples' L5: far S-S is where a scene lane would take it
    ("S-S", 8, 512, 256, None, True),
    ("S-TS", 2, 256, 256, 3, True),
)


def other_port(scene: bs.Scene) -> bs.Scene:
    """The same MZ read at D2: its arms hold an odd number of reflections each (1 and 3, 5 and 7), D1's an even one."""
    return replace(scene, detectors=(scene.detectors[1], scene.detectors[0]))


def hwp_arm_b(delta_deg: float) -> dict[int, tuple[tuple[str, np.ndarray], ...]]:
    """Arm 1 turned by Δψ against arm 0, for an input along local x or y: a half-wave plate at Δψ/2."""
    return {1: ((TOKEN_B, half_wave(math.radians(delta_deg) / 2.0)),)}


CIRCULAR_PAIR = {0: ((TOKEN_A, quarter_wave(math.pi / 4.0)),), 1: ((TOKEN_B, quarter_wave(-math.pi / 4.0)),)}


def route_source(route: str) -> VectorSource | None:
    both = {"jx": SQRT_HALF, "jy": SQRT_HALF, "y_field": "theta"}
    return {
        "scalar": None,
        "one": VectorSource(),
        "two": VectorSource(**both),
        "emitter": VectorSource(jones="emitter"),
        "map": VectorSource(jones="map"),
        "two_cross": VectorSource(**both, inserts={1: ((TOKEN_B, half_wave(math.pi / 8.0)),)}),
        "double": VectorSource(**both, defect="double_replay"),
    }[route]


def run_route(case: Case, config: JobConfig, route: str) -> FringeResult:
    source = route_source(route)
    return fj.run_scene(case.scene, config) if source is None else vf.run_vector_scene(case.scene, config, source)


def case_config(name: str, case: Case) -> tuple[JobConfig, str]:
    """The E2 lane's final combination of this case if its result holds one, else the rule-chosen grids (docstring)."""
    prior = common.read_result(exp_name(name)) or {}
    for row in prior.get("params", {}).get("cases", []):
        if row.get("label") == case.label and row.get("final"):
            return config_from(row["final"]), f"E2 최종 조합 (커밋 {prior['env']['git_commit']})"
    if common.official():
        raise SystemExit(f"{name} {case.label}: no E2 final combination: an official run measures on nothing else")
    broad = case.scene.source.fwhm_um > 0.0
    config = JobConfig(surface_model="straight", levels=LEVELS_EXTENT, n_env=3 if broad else None)
    return config, "규칙 격자 (E2 미보고)"


def accuracy_on_rule_grids(accuracy: dict[str, Any]) -> list[str]:
    """Accuracy rows that did not measure E2's final combination: an official clock must not stand beside them."""
    rows = [*accuracy.get("v_cases", ()), *accuracy.get("two_replay", ())]
    return [f"{row['scene']} {row['label']}" for row in rows if not row["grids"].startswith("E2 최종 조합")]


def small_config(name: str) -> JobConfig:
    """Bounds on the machinery, not results: L0, the smallest grid that holds the tilt rule, every wavelength built."""
    if name == "S-S":
        return JobConfig(field_n=128, det_n=128, m=(15, 5), surface_model="straight")
    return JobConfig(
        field_n=128, det_n=128, m=(15, 5), n_sigma=7, levels=BRUTE_LEVELS, defect="no_window", surface_model="straight"
    )


def _as_quick(config: JobConfig, *, near: bool = True) -> JobConfig:
    if not common.quick():
        return config
    return replace(config, field_n=128 if near else config.field_n, det_n=128, m=(9, 3))


def _chosen(table: dict[str, tuple[int, ...]]) -> list[tuple[str, Case]]:
    """Scene name and case per index; a quick run keeps the first near case of each scene."""
    out = []
    for name, indices in table.items():
        cases = scene_cases(name)
        keep = indices[:1] if common.quick() else indices
        out.extend((name, cases[i]) for i in keep)
    return out


def v_numbers(result: FringeResult, scene: bs.Scene) -> dict[str, float]:
    """The scene's V estimators on the job's maps: over the map, §6.4's area V, and the largest on lit pixels."""
    maps = Maps.of(result)
    total = maps.ia + maps.ib
    lit = total >= 0.1 * float(total.max())
    d_um, _ = rf.UnfoldedScene(scene).shear_opd_um()
    return {
        "v_mutual": mt.v_mutual(maps.mutual, maps.ia, maps.ib),
        "v_area": mt.v_area(maps.mutual, maps.ia, maps.ib, shear_mm=d_um * 1e-3, w_mm=scene.source.w_mm),
        "v_pixel_max": float(np.max(maps.v_map[lit])),
    }


def worst_v(numbers: dict[str, float]) -> float:
    return max(numbers["v_mutual"], numbers["v_area"], numbers["v_pixel_max"])


def _cached(ckpt: common.Checkpoint, kind: str, label: str, config: JobConfig | None, make: Callable[[], Any]) -> Any:
    key = {"rev": REV, "kind": kind, "label": label, "config": None if config is None else config.key()}
    found = ckpt.get(key)
    if found is None:
        start = time.perf_counter()
        found = ckpt.put(key, make())
        print(f"  {kind} {label}: {time.perf_counter() - start:.1f} s", flush=True)
    return found


# --- accuracy -------------------------------------------------------------------------------------------------------


def bit_row(case: Case, config: JobConfig, arm_index: int) -> dict[str, Any]:
    """AC-42: x alone on one arm, y ``None`` and y a 0 field, against scalar."""
    arm = case.scene.arms_at(case.scene.detector.id)[arm_index]
    scene = replace(case.scene, arms=(arm,))
    first = fj.run_scene(scene, config)
    again = fj.run_scene(scene, config)
    none = vf.run_vector_scene(scene, config)
    zero = vf.run_vector_scene(scene, config, VectorSource(jy=1.0, y_field="zero"))
    return {
        "arm": " ".join(arm.signature),
        "reflections": vf.arm_jones(scene, arm).reflections,
        "scalar_repeats_bits": bool(np.array_equal(first.intensity, again.intensity)),
        "y_none_bits": bool(np.array_equal(first.intensity, none.intensity)),
        "y_zero_bits": bool(np.array_equal(first.intensity, zero.intensity)),
        "y_zero_replays": zero.n_replays,
        "scalar_replays": first.n_replays,
        "m": list(first.m),
        "n_nodes": first.n_nodes,
        "peak": float(first.intensity.max()),
        "defects": list(first.defects),
    }


def port_row(name: str, index: int) -> dict[str, Any]:
    """D2 in a job: the vector sum against scalar, and the two ports' interference terms, which must cancel in power
    whatever the polarization: a sign of the chain that V cannot see would add them instead."""
    case = scene_cases(name)[index]
    config = replace(small_config(name), defect=None)
    d2_scene = other_port(case.scene)
    scalar_d1, scalar_d2 = fj.run_scene(case.scene, config), fj.run_scene(d2_scene, config)
    rows: dict[str, Any] = {"scene": name, "label": case.label, "states": {}}
    for title, jx, jy in (("x", 1.0, 0.0), ("y (s)", 0.0, 1.0), ("45°", SQRT_HALF, SQRT_HALF)):
        source = VectorSource(jx=jx, jy=jy)
        d1 = vf.with_output_jones(scalar_d1, case.scene, source)
        d2 = vf.with_output_jones(scalar_d2, d2_scene, source)
        arms = float(np.sum(d1.arm_intensity) + np.sum(d2.arm_intensity))
        balance = (float(np.sum(d1.intensity)) + float(np.sum(d2.intensity)) - arms) / arms
        rows["states"][title] = {
            "d2_rel_l2_to_scalar": mt.rel_l2(d2.intensity, scalar_d2.intensity),
            "power_balance": abs(balance),
            "v_d1": v_numbers(d1, case.scene)["v_mutual"],
            "v_d2": v_numbers(d2, d2_scene)["v_mutual"],
        }
    real = vf.run_vector_scene(d2_scene, config)
    rows["real_rerun_i_rel_l2"] = mt.rel_l2(real.intensity, scalar_d2.intensity)
    return rows


def rule_y_row(name: str, index: int) -> dict[str, Any]:
    """The rule's M is taken on the x component: does the y component's narrower beam ask for more?"""
    case = scene_cases(name)[index]
    config = case_config(name, case)[0]
    src = case.scene.source
    scene_y = replace(case.scene, source=replace(src, theta_rad=src.theta_rad * 0.75))
    plan_x, plan_y = fj.plan_job(case.scene, config), fj.plan_job(scene_y, config)
    return {
        "scene": name,
        "label": case.label,
        "m_x": list(plan_x.m),
        "m_y": list(plan_y.m),
        "w_x_mm": plan_x.rule.w_detector_mm,
        "w_y_mm": plan_y.rule.w_detector_mm,
    }


def four_real_steps(scene_at: Callable[[float], bs.Scene], config: JobConfig, source: VectorSource | None) -> float:
    """§6.2's 4-step through whole jobs at four mirror positions: V from the sums of the intensities alone. Centred on
    the frame, ``scene_at(k − 1.5)``: the steps span 3λ/4 of OPD, and on the slope of the coherence envelope (S-TS at
    OPD 4 µm: d ln V/dΔ = −0.33 per µm) steps from the frame onward read V that far away: 3.5 % high, usage 1.76 on
    ``0.02·max(V, 0.2)``, in this lane's first run (N_σ fixed at 7 there). A central step cancels that to first
    order."""
    sums = []
    for k in range(4):
        scene = scene_at(k - 1.5)
        result = fj.run_scene(scene, config) if source is None else vf.run_vector_scene(scene, config, source)
        sums.append(float(np.sum(result.intensity)))
    return float(mt.four_step(*sums).v)


def v_row(name: str, case: Case, config: JobConfig) -> dict[str, Any]:
    """One frame: the scalar job, a real re-run through the route, then its last step under each polarization."""
    scene = case.scene
    scalar = fj.run_scene(scene, config)
    base = v_numbers(scalar, scene)
    scored = score(scalar, scene, reference_maps(scene))
    real = vf.run_vector_scene(scene, config)
    ref = scored.get("v_area_ref")
    row: dict[str, Any] = {
        "scene": name,
        "label": case.label,
        "m": list(scalar.m),
        "n_sigma": scalar.n_sigma,
        "n_nodes": scalar.n_nodes,
        "defects": list(scalar.defects),
        "v_scalar": base,
        "v_area_ref": ref,
        "v_area_usage": scored.get("v_area_usage"),
        "real_rerun_i_rel_l2": mt.rel_l2(real.intensity, scalar.intensity),
        "real_rerun_arm_bits": all(
            np.array_equal(a, b) for a, b in zip(real.arm_intensity, scalar.arm_intensity, strict=True)
        ),
    }
    states = {"x": (1.0, 0.0), "y (s)": (0.0, 1.0), "45°": (SQRT_HALF, SQRT_HALF)}
    row["two_arm_rel_l2"] = {
        title: mt.rel_l2(vf.with_output_jones(scalar, scene, VectorSource(jx=x, jy=y)).intensity, scalar.intensity)
        for title, (x, y) in states.items()
    }
    sweep = []
    for deg in DELTAS_DEG:
        numbers = v_numbers(vf.with_output_jones(scalar, scene, VectorSource(inserts=hwp_arm_b(deg))), scene)
        expected = abs(math.cos(math.radians(deg)))
        entry = {"deg": deg, **numbers, "expected_ratio": expected}
        if deg < 90.0:
            entry["rel_dev"] = abs(numbers["v_mutual"] / base["v_mutual"] - expected) / expected
            if ref is not None:
                entry["usage_ref"] = abs(numbers["v_area"] - expected * ref) / (0.02 * max(expected * ref, 0.2))
        sweep.append(entry)
    row["sweep"] = sweep
    row["orthogonal"] = {}
    pairs = {
        "x, HWP 45°": VectorSource(inserts=hwp_arm_b(90.0)),
        "y, HWP 45°": VectorSource(jx=0.0, jy=1.0, inserts=hwp_arm_b(90.0)),
        "x, 원편광 쌍": VectorSource(inserts=CIRCULAR_PAIR),
    }
    for title, source in pairs.items():
        out = vf.with_output_jones(scalar, scene, source)
        power = max(mt.rel_l2(a, b) for a, b in zip(out.arm_intensity, scalar.arm_intensity, strict=True))
        row["orthogonal"][title] = {**v_numbers(out, scene), "arm_power_rel_l2": power}
    tilted = vf.run_vector_scene(scene, config, VectorSource(jones="emitter", inserts=hwp_arm_b(90.0)))
    row["orthogonal_tilt"] = v_numbers(tilted, scene)
    return row


def literal_row(name: str, case: Case, title: str, source: VectorSource) -> dict[str, Any]:
    """The pair form of the job against plan line 300 written out, on L0, and V from those intensities alone."""
    config = small_config(name)
    literal = vf.LiteralSum()
    start = time.perf_counter()
    result = vf.run_vector_scene(case.scene, config, source, literal=literal)
    wall = time.perf_counter() - start
    start = time.perf_counter()
    plain = vf.run_vector_scene(case.scene, config, source)
    wall_plain = time.perf_counter() - start
    four = mt.four_step(*literal.images)
    v_mutual_map = mt.v_map_from_mutual(result.mutual[(0, 1)], *result.arm_intensity)
    lit = four.mean >= 0.1 * float(four.mean.max())
    return {
        "scene": name,
        "label": case.label,
        "source": title,
        "i_rel_l2": mt.rel_l2(literal.images[0], result.intensity),
        "plain_vs_pair_rel_l2": mt.rel_l2(plain.intensity, result.intensity),
        "v_max_abs_err": float(np.max(np.abs(four.v - v_mutual_map)[lit])),
        "v_literal_max": float(np.max(four.v[lit])),
        "wall_literal_s": wall,
        "wall_plain_s": wall_plain,
    }


def two_replay_row(name: str, case: Case, config: JobConfig) -> dict[str, Any]:
    scene = case.scene
    scalar = fj.run_scene(scene, config)
    peak = float(scalar.intensity.max())
    both = {"jx": SQRT_HALF, "jy": SQRT_HALF}
    same = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same"))
    one_45 = vf.with_output_jones(scalar, scene, VectorSource(**both))
    zero = vf.run_vector_scene(scene, config, VectorSource(jy=1.0, y_field="zero"))
    mix = {1: ((TOKEN_B, half_wave(math.pi / 8.0)),)}
    cross_two = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=mix))
    cross_one = vf.with_output_jones(scalar, scene, VectorSource(**both, inserts=mix))
    orth = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="same", inserts=hwp_arm_b(0.0)))
    theta = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="theta"))
    src = scene.source
    scene_y = replace(scene, source=replace(src, theta_rad=src.theta_rad * 0.75))
    config_y = replace(config, m=tuple(scalar.m), n_sigma=None if src.fwhm_um == 0.0 else scalar.n_sigma)
    scalar_y = fj.run_scene(scene_y, config_y)
    expected = 0.5 * (scalar.intensity + scalar_y.intensity)
    return {
        "scene": name,
        "label": case.label,
        "m": list(scalar.m),
        "n_replays": {"scalar": scalar.n_replays, "two": theta.n_replays},
        "same_45_rel_l2": mt.rel_l2(same.intensity, scalar.intensity),
        "same_45_max_abs": float(np.max(np.abs(same.intensity - scalar.intensity))) / peak,
        "one_45_rel_l2": mt.rel_l2(one_45.intensity, scalar.intensity),
        "one_45_max_abs": float(np.max(np.abs(one_45.intensity - scalar.intensity))) / peak,
        "zero_arm_bits": all(
            np.array_equal(a, b) for a, b in zip(zero.arm_intensity, scalar.arm_intensity, strict=True)
        ),
        "zero_mutual_rel_l2": mt.rel_l2(zero.mutual[(0, 1)], scalar.mutual[(0, 1)]),
        "cross_rel_l2": mt.rel_l2(cross_two.intensity, cross_one.intensity),
        "orthogonal": v_numbers(orth, scene),
        "v_scalar": v_numbers(scalar, scene),
        "theta_vs_two_scalars_rel_l2": mt.rel_l2(theta.intensity, expected),
        "theta_mutual_rel_l2": mt.rel_l2(theta.mutual[(0, 1)], 0.5 * (scalar.mutual[(0, 1)] + scalar_y.mutual[(0, 1)])),
        "theta_vs_scalar_rel_l2": mt.rel_l2(theta.intensity, scalar.intensity),
        "field_dx_mm": {"x": scalar.field_dx_mm, "y_scalar": scalar_y.field_dx_mm},
    }


def conductor_vector(scene: bs.Scene, arm: bs.Arm, axis: np.ndarray) -> np.ndarray:
    """``E′ = −reflect(E)`` straight from the parts' normals, with no basis in it: the check on ``ArmJones.vector``."""
    e = axis.astype(np.float64)
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            n = np.asarray(scene.part(part_id).normal, dtype=np.float64)
            n = n / np.linalg.norm(n)
            e = -(e - 2.0 * float(e @ n) * n)
    return e


def frame_rows() -> list[dict[str, Any]]:
    """The chain against the pipeline's frame and against ``conductor_vector``, every arm, both surface models."""
    rows = []
    for name, index, port in (("S-S", 1, "D1"), ("S-TS", 1, "D1"), ("S-S", 1, "D2"), ("S-TS", 1, "D2")):
        case = scene_cases(name)[index]
        scene = case.scene if port == "D1" else other_port(case.scene)
        for model in ("straight", "ray"):
            config = JobConfig(field_n=128, det_n=128, m=(3, 3), surface_model=model)
            plan = fj.plan_job(scene, config)
            jones = vf.plan_jones(plan, VectorSource())
            x, y, _ = vf.source_axes(plan.scene)
            arms = plan.scene.arms_at(plan.scene.detector.id)
            errors, conductor, chain = [], [], []
            for k, j in enumerate(jones):
                frame = np.asarray(plan.centre_arms[k].field.frame.matrix, dtype=np.float64)
                errors.append(
                    max(
                        float(np.max(np.abs(frame[:3, 0] - j.basis[0]))),
                        float(np.max(np.abs(frame[:3, 1] - j.basis[1]))),
                        float(np.max(np.abs(frame[:3, 2] - j.direction))),
                    )
                )
                for axis, state in ((x, (1.0, 0.0)), (y, (0.0, 1.0))):
                    conductor.append(
                        float(np.max(np.abs(j.vector(state) - conductor_vector(plan.scene, arms[k], axis))))
                    )
                    chain.append(float(np.max(np.abs(j.vector(state) - j.chain @ axis))))
            _, _, tables = vf.arm_tables(jones, VectorSource(jx=1.0, jy=1.0, y_field="same"))
            rows.append(
                {
                    "scene": f"{name} {port}",
                    "model": model,
                    "reflections": [j.reflections for j in jones],
                    "frame_max_abs": max(errors),
                    "conductor_max_abs": max(conductor),
                    "chain_max_abs": max(chain),
                    "g_xx_xy_yx_yy": [[z.real, z.imag] for z in tables[(0, 1)].ravel()],
                }
            )
    return rows


def parity_rows(*, mirror_sign: float = -1.0) -> list[dict[str, Any]]:
    """1, 2 and 3 mirrors (E1b's scene): odd counts are where the conductor's sign shows; S-S and S-TS are all even."""
    rows = []
    for n in (1, 2, 3):
        scene = bs.e1b_parity(n)
        arm = scene.arms[0]
        j = vf.arm_jones(scene, arm, mirror_sign=mirror_sign)
        x, y, _ = vf.source_axes(scene)
        err = max(
            float(np.max(np.abs(j.vector(state) - conductor_vector(scene, arm, axis))))
            for axis, state in ((x, (1.0, 0.0)), (y, (0.0, 1.0)))
        )
        rows.append({"mirrors": n, "conductor_max_abs": err, "local_diag": [z.real for z in np.diag(j.local)]})
    return rows


def tilt_row(far: bool) -> dict[str, Any]:
    """V of the orthogonal pair with each emitter's own chief, at u = 0, against ``⟨α_x²⟩``: a number that is not 0."""
    scene = bs.s_s(0.0, far=far)
    a_mm = 1.0 if far else 0.2
    config = JobConfig(field_n=512 if far else 128, det_n=128, m=(7, 7), surface_model="straight")
    tilted = vf.run_vector_scene(scene, config, VectorSource(jones="emitter", inserts=hwp_arm_b(90.0)))
    plan = fj.plan_job(scene, config)
    distance = math.dist(scene.source.position, scene.part("COL").position)
    alpha_x = plan.emitters[:, 0] / distance
    expected = float(np.mean(alpha_x * alpha_x))
    numbers = v_numbers(tilted, scene)
    return {
        "a_mm": a_mm,
        **numbers,
        "mean_alpha_x2": expected,
        "rel_dev": abs(numbers["v_mutual"] - expected) / expected,
    }


def fan_rows() -> list[dict[str, Any]]:
    """The Jones map on the gated scenes: how far they are from plan line 299's degenerate case, and what it holds."""
    rows = []
    for name, index in (("S-S", 1), ("S-TS", 1)):
        case = scene_cases(name)[index]
        config = JobConfig(field_n=128, det_n=128, m=(3, 3), surface_model="straight")
        plan = fj.plan_job(case.scene, config)
        source = VectorSource()
        jones = vf.plan_jones(plan, source)
        maps = [vf.fan_jones_map(plan, k, jones[k], source) for k in range(len(jones))]
        rows.append(
            {
                "scene": name,
                "last_over_max": [m.det_a[-1] / max(m.det_a) for m in maps],
                "degenerate": [m.degenerate for m in maps],
                "map_spread": [
                    float(np.max(np.abs(m.vector - jones[k].vector((1.0, 0.0))[:, None, None])))
                    for k, m in enumerate(maps)
                ],
            }
        )
    return rows


def sign_control(delta_rad: float) -> dict[str, float]:
    """A retarder's lag against the same lag as a real path: arm b, slow-axis input. Both must give one fringe phase."""
    n = 16
    amp = np.ones((n, n), np.complex64)
    g = np.zeros((n, n))
    wl_um = 0.53
    extra_mm = delta_rad / (2.0 * math.pi) * wl_um * 1e-3
    a = cmp.ArmAtDetector(amp, g, 1.0, wl_um, 100.0)
    b_longer = cmp.ArmAtDetector(amp, g, 1.0, wl_um, 100.0 + extra_mm)
    b_same = cmp.ArmAtDetector(amp, g, 1.0, wl_um, 100.0)
    by_path = complex(np.mean(cmp.pair_mutual(a, b_longer)))
    plate = vf.waveplate(0.0, delta_rad)  # fast along x, slow along y
    p_a, p_b = np.array([0.0, 1.0], complex), plate @ np.array([0.0, 1.0], complex)
    by_plate = complex(np.mean(cmp.pair_mutual(a, b_same))) * complex(p_a @ p_b.conj())
    return {
        "phase_path_rad": math.atan2(by_path.imag, by_path.real),
        "phase_plate_rad": math.atan2(by_plate.imag, by_plate.real),
    }


def run_accuracy(ckpt: common.Checkpoint) -> dict[str, Any]:
    bits, v_cases, literals, replays = [], [], [], []
    with common.cpu_slots(1):
        for name, case in _chosen(BIT_CASES):
            config, _ = case_config(name, case)
            config = _as_quick(config, near=not case.scene.scan.get("far"))
            for arm_index in (0, 1):
                bits.append(
                    {
                        "scene": name,
                        "label": case.label,
                        "model": config.surface_model,
                        **_cached(
                            ckpt,
                            "bits",
                            f"{name} {case.label} arm {arm_index}",
                            config,
                            lambda c=case, cf=config, k=arm_index: bit_row(c, cf, k),
                        ),
                    }
                )
        for name, case in _chosen({"S-S": (2,), **({} if common.quick() else {"S-TS": (1,)})}):  # surface_op.ray too
            config = replace(
                small_config(name), surface_model="ray", defect=None, n_sigma=3 if name == "S-TS" else None
            )
            for arm_index in (0, 1):
                bits.append(
                    {
                        "scene": name,
                        "label": case.label,
                        "model": "ray",
                        **_cached(
                            ckpt,
                            "bits-ray",
                            f"{name} {case.label} arm {arm_index}",
                            config,
                            lambda c=case, cf=config, k=arm_index: bit_row(c, cf, k),
                        ),
                    }
                )
        for name, index in (("S-S", 2),) if common.quick() else (("S-S", 2), ("S-TS", 1)):  # odd arms, at D2
            base = scene_cases(name)[index]
            case = Case(index, f"{base.label}, D2", other_port(base.scene))
            config = replace(small_config(name), defect=None, n_sigma=3 if name == "S-TS" else None)
            for arm_index in (0, 1):
                bits.append(
                    {
                        "scene": name,
                        "label": case.label,
                        "model": config.surface_model,
                        **_cached(
                            ckpt,
                            "bits-d2",
                            f"{name} {case.label} arm {arm_index}",
                            config,
                            lambda c=case, cf=config, k=arm_index: bit_row(c, cf, k),
                        ),
                    }
                )
        ports = [
            _cached(ckpt, "port", name, None, lambda n=name: port_row(n, 1))
            for name in (("S-S",) if common.quick() else ("S-S", "S-TS"))
        ]
        rule_y = [
            _cached(ckpt, "rule-y", f"{name} {case.index}", None, lambda n=name, i=case.index: rule_y_row(n, i))
            for name, case in _chosen(GATED_CASES)
        ]
        for name, case in _chosen(V_CASES):
            config, grids = case_config(name, case)
            config = _as_quick(config, near=not case.scene.scan.get("far"))
            row = _cached(ckpt, "v", f"{name} {case.label}", config, lambda n=name, c=case, cf=config: v_row(n, c, cf))
            v_cases.append({**row, "grids": grids})
        sources = {
            "Δψ = 0°": VectorSource(inserts=hwp_arm_b(0.0)),
            "Δψ = 30°": VectorSource(inserts=hwp_arm_b(30.0)),
            "Δψ = 90°": VectorSource(inserts=hwp_arm_b(90.0)),
            "원편광 쌍": VectorSource(inserts=CIRCULAR_PAIR),
            "2 replay, theta": VectorSource(jx=SQRT_HALF, jy=SQRT_HALF, y_field="theta"),
        }
        for name, index in (("S-S", 1),) if common.quick() else (("S-S", 1), ("S-TS", 1)):
            case = scene_cases(name)[index]
            for title, source in sources.items():
                literals.append(
                    _cached(
                        ckpt,
                        "literal",
                        f"{name} {case.label} {title}",
                        small_config(name),
                        lambda n=name, c=case, t=title, s=source: literal_row(n, c, t, s),
                    )
                )
        for name, case in _chosen({"S-S": (1,), "S-TS": (1,)}):
            config, grids = case_config(name, case)
            config = _as_quick(config)
            row = _cached(
                ckpt, "two", f"{name} {case.label}", config, lambda n=name, c=case, cf=config: two_replay_row(n, c, cf)
            )
            replays.append({**row, "grids": grids})

        d_s = bs.d_for_u_um(0.5, 0.2)
        d_ts, dt_ts = 133.0, bs.delta_t_for_opd_mm(4.0, 133.0)
        step_s = bs.LED_UM / 4.0  # M_A's move is the OPD: a quarter wave steps the arm phase by π/2
        step_ts = bs.LED_UM / 8.0 * 1e-3  # Δ_t counts twice in the OPD
        s_at = lambda k: bs.s_s(d_s + k * step_s)  # noqa: E731
        ts_at = lambda k: bs.s_ts(d_ts, dt_ts + k * step_ts)  # noqa: E731
        four_config = {"S-S": small_config("S-S"), "S-TS": replace(small_config("S-TS"), defect=None, n_sigma=None)}
        four_steps = _cached(
            ckpt,
            "four-steps-centred",
            "S-S, S-TS",
            None,
            lambda: {
                name: {
                    "scalar": four_real_steps(at, four_config[name], None),
                    "scalar_v_mutual": v_numbers(fj.run_scene(at(0.0), four_config[name]), at(0.0))["v_mutual"],
                    "orthogonal": four_real_steps(at, four_config[name], VectorSource(inserts=hwp_arm_b(90.0))),
                }
                for name, at in (("S-S", s_at), *(() if common.quick() else (("S-TS", ts_at),)))
            },
        )
        tilt = [_cached(ckpt, "tilt", f"far={far}", None, lambda f=far: tilt_row(f)) for far in (False, True)]
        frames = _cached(ckpt, "frames", "S-S, S-TS", None, frame_rows)
        parity = parity_rows()
        fans = _cached(ckpt, "fans", "S-S, S-TS", None, fan_rows)
    return {
        "bits": bits,
        "v_cases": v_cases,
        "literal": literals,
        "two_replay": replays,
        "four_steps": four_steps,
        "four_step_frames": {
            "S-S": {"d_um": d_s, "opd_um": d_s, "u": 0.5, "moved": "M_A", "step_um": step_s, "offsets": "k − 1.5"},
            "S-TS": {
                "d_um": d_ts,
                "opd_um": 4.0,
                "moved": "Tb2, Tb3 (Δ_t)",
                "step_um": step_ts * 1e3,
                "offsets": "k − 1.5",
            },
        },
        "ports": ports,
        "rule_y": rule_y,
        "tilt": tilt,
        "frames": frames,
        "parity": parity,
        "fans": fans,
    }


# --- negative controls ----------------------------------------------------------------------------------------------


def run_controls(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """Each control is a planted defect through the estimator of the row it threatens (module docstring)."""
    scene = bs.s_s(0.0)
    config = JobConfig(field_n=128, det_n=128, m=(9, 3), surface_model="straight")
    both = {"jx": SQRT_HALF, "jy": SQRT_HALF}

    def control(title: str, expected: str, make: Callable[[], tuple[bool, str]]) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            caught, observed = make()
            return {"name": title, "expected": expected, "observed": observed, "ok": bool(caught)}

        return _cached(ckpt, "control", title, config, run)

    def no_pair_factor() -> tuple[bool, str]:
        out = vf.run_vector_scene(scene, config, VectorSource(inserts=hwp_arm_b(90.0), defect="no_pair_factor"))
        v = worst_v(v_numbers(out, scene))
        return v > LIMIT_ORTH_V, f"직교 V = {v:.3f}, 한도 {LIMIT_ORTH_V}"

    def no_conj() -> tuple[bool, str]:
        line = worst_v(v_numbers(vf.run_vector_scene(scene, config, _defect_linear("no_conj")), scene))
        out = vf.run_vector_scene(scene, config, VectorSource(inserts=CIRCULAR_PAIR, defect="no_conj"))
        v = worst_v(v_numbers(out, scene))
        return (
            v > LIMIT_ORTH_V and line <= LIMIT_ORTH_V,
            f"선형 쌍 V = {line:.1e} (못 봄), 원편광 쌍 V = {v:.3f} (잡힘)",
        )

    def _defect_linear(defect: str) -> VectorSource:
        return VectorSource(inserts=hwp_arm_b(90.0), defect=defect)

    def retardance_sign() -> tuple[bool, str]:
        good = sign_control(0.5 * math.pi)
        flipped = sign_control(-0.5 * math.pi)["phase_plate_rad"]  # the plate's sign turned, the path as it was
        mismatch = abs(math.remainder(good["phase_path_rad"] - flipped, 2.0 * math.pi))
        agree = abs(math.remainder(good["phase_path_rad"] - good["phase_plate_rad"], 2.0 * math.pi))
        return agree < 1e-6 and mismatch > 1.0, f"옳은 부호 위상차 {agree:.1e} rad, 뒤집은 부호 {mismatch:.2f} rad"

    def lost_arm() -> tuple[bool, str]:
        scalar = fj.run_scene(scene, config)
        out = vf.run_vector_scene(scene, config, _defect_linear("drop_arm"))
        v = worst_v(v_numbers(out, scene))
        power = mt.rel_l2(out.arm_intensity[1], scalar.arm_intensity[1])
        return (
            v <= LIMIT_ORTH_V and power > TOL_ARM_POWER,
            f"V = {v:.1e} (직교 한도 통과), 팔 전력 rel L2 = {power:.2f} (잡힘)",
        )

    def mirror_plus() -> tuple[bool, str]:
        scalar = fj.run_scene(scene, config)
        out = vf.run_vector_scene(scene, config, VectorSource(defect="mirror_plus"))
        rel = mt.rel_l2(out.intensity, scalar.intensity)
        parity = parity_rows(mirror_sign=+1.0)
        by_count = {row["mirrors"]: row["conductor_max_abs"] for row in parity}
        return rel <= LIMIT_TWO_ARM and by_count[1] > 1.0 and by_count[3] > 1.0, (
            f"S-S rel L2 = {rel:.1e} (못 봄, 짝수 반사), "
            f"거울 1·2·3장 도체 대비 {by_count[1]:.1f}, {by_count[2]:.1e}, {by_count[3]:.1f}"
        )

    def y_as_x() -> tuple[bool, str]:
        src = scene.source
        fixed = replace(config, m=(9, 3))
        expected = 0.5 * (
            fj.run_scene(scene, fixed).intensity
            + fj.run_scene(replace(scene, source=replace(src, theta_rad=src.theta_rad * 0.75)), fixed).intensity
        )
        good = vf.run_vector_scene(scene, fixed, VectorSource(**both, y_field="theta"))
        bad = vf.run_vector_scene(scene, fixed, VectorSource(**both, y_field="theta", defect="y_as_x"))
        rel_good, rel_bad = mt.rel_l2(good.intensity, expected), mt.rel_l2(bad.intensity, expected)
        return (
            rel_bad > LIMIT_I >= rel_good,
            f"두 스칼라 합 대비 rel L2: 옳은 경로 {rel_good:.1e}, 심은 결함 {rel_bad:.2f}",
        )

    def replay_count() -> tuple[bool, str]:
        scalar = fj.run_scene(scene, config)
        two = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="theta"))
        doubled = vf.run_vector_scene(scene, config, VectorSource(**both, y_field="theta", defect="double_replay"))
        n_e = scalar.m[0] * scalar.m[1]
        expected = 2 * 2 * n_e - 2  # two arms, two components; the centre's x is the build
        return two.n_replays == expected and doubled.n_replays != expected, (
            f"기대 {expected}, 2 replay {two.n_replays}, 두 번씩 {doubled.n_replays}, 스칼라 {scalar.n_replays}"
        )

    def angle_off() -> tuple[bool, str]:
        out = vf.run_vector_scene(scene, config, VectorSource(inserts=hwp_arm_b(90.0 - ANGLE_OFF_DEG)))
        v = v_numbers(out, scene)["v_mutual"]
        return v > LIMIT_ORTH_V, f"Δψ = {90.0 - ANGLE_OFF_DEG}°: V = {v:.2e}, 한도 {LIMIT_ORTH_V}"

    def literal_bits() -> tuple[bool, str]:
        arm = scene.arms_at(scene.detector.id)[0]
        one_arm = replace(scene, arms=(arm,))
        scalar = fj.run_scene(one_arm, config)
        literal = vf.LiteralSum()
        c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        vf.run_vector_scene(one_arm, config, VectorSource(jx=c, jy=s), literal=literal)
        differing = int(np.count_nonzero(literal.images[0] != scalar.intensity))
        rel = mt.rel_l2(literal.images[0], scalar.intensity)
        return (
            differing > 0,
            f"3-D 합 그대로: 다른 픽셀 {differing}개, rel L2 {rel:.1e} (bit 시험은 잡고 rel L2는 못 봄)",
        )

    return [
        control("쌍 인자 누락 (V 불변)", "직교 V가 한도 위", no_pair_factor),
        control("켤레 누락", "선형은 못 보고 원편광 쌍이 잡는다", no_conj),
        control("지연 부호 반전 (V 불변)", "실제 경로 지연과의 무늬 위상이 어긋난다", retardance_sign),
        control("한 팔 전력 소실", "V는 한도 안, 팔 전력 행이 잡는다", lost_arm),
        control("거울 +reflect (V 불변)", "S-S는 못 보고 홀수 반사 도체 대비가 잡는다", mirror_plus),
        control("y가 x 진폭을 replay", "두 스칼라 합에서 벗어난다", y_as_x),
        control("replay 횟수", "성분마다 1 replay, 두 번이면 잡힌다", replay_count),
        control(f"각도 {ANGLE_OFF_DEG}° 어긋남", "직교 V가 한도 위", angle_off),
        control("3-D 합 그대로 쓴 단일 팔", "bit 시험이 잡는다", literal_bits),
    ]


# --- the clock ------------------------------------------------------------------------------------------------------


def _rotated(routes: tuple[str, ...], k: int) -> tuple[str, ...]:
    shift = k % len(routes)
    return routes[shift:] + routes[:shift]


def clock_case(
    rec: common.TimedRecord,
    ckpt: common.Checkpoint,
    name: str,
    case: Case,
    config: JobConfig,
    routes: tuple[str, ...],
    rounds: int,
) -> dict[str, Any]:
    """``rounds`` cold samples of each route, in turn."""
    table: dict[str, dict[str, Any]] = {r: {"wall_ms": [], "cpu_ms": [], "seconds": []} for r in routes}
    k = 0
    limit = rounds
    while k < limit:
        for route in _rotated(routes, k):
            key = {"rev": REV, "clock": f"{name} {case.label}", "route": route, "round": k, "config": config.key()}
            found = None if common.official() else ckpt.get(key)
            if found is None:
                cpu = time.process_time()
                with rec.sample():
                    result = run_route(case, config, route)
                found = {
                    "wall_ms": rec.samples_ms[-1],
                    "cpu_ms": 1e3 * (time.process_time() - cpu),
                    "seconds": result.seconds,
                    "n_replays": result.n_replays,
                    "n_nodes": result.n_nodes,
                    "m": list(result.m),
                    "n_sigma": result.n_sigma,
                    "det_n": result.det.nx,
                    "defects": list(result.defects),
                }
                del result
                gc.collect()
                if not common.official():
                    found = ckpt.put(key, found)
                print(f"  {name} {case.label} {route}: {found['wall_ms'] / 1e3:.1f} s", flush=True)
            row = table[route]
            row["wall_ms"].append(found["wall_ms"])
            row["cpu_ms"].append(found["cpu_ms"])
            row["seconds"].append(found["seconds"])
            row.update({f: found[f] for f in ("n_replays", "n_nodes", "m", "n_sigma", "det_n", "defects")})
        if common.official() and k == 0 and table["scalar"]["wall_ms"][0] > 1e3 * LIMIT_S:
            limit = min(limit, ROUNDS_OVER_LIMIT)
        k += 1
    out: dict[str, Any] = {"scene": name, "label": case.label, "config": config.key(), "rounds": k, "routes": {}}
    base = table["scalar"]
    for route, row in table.items():
        keys = row["seconds"][0]
        stats = {
            "wall_ms": row["wall_ms"],
            "cpu_ms": row["cpu_ms"],
            "splits_median_s": {f: float(np.median([s.get(f, 0.0) for s in row["seconds"]])) for f in keys},
            "n_replays": row["n_replays"],
            "n_nodes": row["n_nodes"],
            "m": row["m"],
            "n_sigma": row["n_sigma"],
            "det_n": row["det_n"],
            "defects": row["defects"],
        }
        for clock in ("wall", "cpu"):
            samples, scalar = np.array(row[f"{clock}_ms"]), np.array(base[f"{clock}_ms"])
            stats[f"{clock}_median_ratio"] = float(np.median(samples) / np.median(scalar))
            stats[f"{clock}_max_ratio"] = float(samples.max() / scalar.max())
        out["routes"][route] = stats
    return out


def clock_table() -> dict[str, tuple[int, ...]]:
    """``GATED_CASES`` and each scene's slowest E2 final: L5 on one frame moves which job is the largest."""
    table = dict(GATED_CASES)
    for name, indices in GATED_CASES.items():
        rows = (common.read_result(exp_name(name)) or {}).get("params", {}).get("cases", [])
        if rows:
            slowest = max(range(len(rows)), key=lambda i: rows[i]["wall_s"])
            table[name] = tuple(sorted({*indices, slowest}))
    return table


def run_timing(ckpt: common.Checkpoint) -> tuple[dict[str, Any], common.TimedRecord]:
    """Module docstring. The smallest gated case warms the process up first: imports happen once per session."""
    chosen = _chosen(clock_table())
    cases, extras = [], []
    with common.timed_section() as rec, common.cpu_slots(1):
        load_before = None if rec.official else common.other_cpu()
        warm_name, warm_case = chosen[0]
        warm_config = _as_quick(case_config(warm_name, warm_case)[0])
        start = time.perf_counter()
        for route in ("scalar", "one", "two"):
            run_route(warm_case, warm_config, route)
        warmup_s = time.perf_counter() - start
        for name, case in chosen:
            config, grids = case_config(name, case)
            config = _as_quick(config, near=not case.scene.scan.get("far"))
            if common.quick():
                rounds = 1
            elif rec.official:
                rounds = ROUNDS_OFFICIAL
            else:
                rounds = ROUNDS_PROVISIONAL.get(name, {}).get(case.index, ROUNDS_DEFAULT)
            cases.append({**clock_case(rec, ckpt, name, case, config, GATED_ROUTES, rounds), "grids": grids})
        for name, index, field_n, det_n, n_env, l5 in () if rec.official or common.quick() else GRID_CORNERS:
            case = scene_cases(name)[index]
            levels = (LEVELS_EXTENT if n_env is not None else BRUTE_LEVELS) | ({"L5"} if l5 else set())
            config = JobConfig(field_n=field_n, det_n=det_n, levels=levels, n_env=n_env, surface_model="straight")
            row = clock_case(rec, ckpt, name, case, config, GATED_ROUTES, ROUNDS_DEFAULT)
            nodes = "L0" if n_env is None else n_env
            corner = f"코너: 필드 {field_n}², 검출 {det_n}², N_env {nodes}" + (", L5" if l5 else "")
            cases.append({**row, "grids": corner, "corner": True})
        for name, index in EXTRA_CASE.items():
            case = scene_cases(name)[index]
            config, grids = case_config(name, case)
            rounds = 1 if common.quick() else ROUNDS_EXTRA
            extras.append(
                {**clock_case(rec, ckpt, name, case, _as_quick(config), EXTRA_ROUTES, rounds), "grids": grids}
            )
        load_after = None if rec.official else common.other_cpu()
    timing = {
        "cases": cases,
        "extras": extras,
        "budget_probe": budget_probe(),
        "warmup_s": warmup_s,
        "load_before": load_before,
        "load_after": load_after,
        "threads": "cpu_slots 무효(4 + 4 예산)" if rec.official else "cpu_slots(1): 1 스레드",
        "official": rec.official,
    }
    return timing, rec


def budget_probe(rounds: int = 3) -> dict[str, Any]:
    """Runs under 20 s with the real budget of 4 threads, no slot held: the pool's path, provisional like the rest."""
    if common.official() or common.quick():
        return {"skipped": "공식·quick 실행에서는 돌지 않는다"}
    locks.wait_while_perf_pending()
    out: dict[str, Any] = {"budget_threads": wfft.fft_threads(), "cases": []}
    for name, index in (("S-S", 2), ("S-TS", 1)):
        case = scene_cases(name)[index]
        config = case_config(name, case)[0]
        samples: dict[str, list[float]] = {route: [] for route in GATED_ROUTES}
        for k in range(rounds):
            for route in _rotated(GATED_ROUTES, k):
                wfft.clear_caches()
                start = time.perf_counter()
                run_route(case, config, route)
                samples[route].append(1e3 * (time.perf_counter() - start))
        medians = {route: float(np.median(values)) for route, values in samples.items()}
        out["cases"].append(
            {
                "scene": name,
                "label": case.label,
                "wall_ms": samples,
                "median_ratio": {route: medians[route] / medians["scalar"] for route in GATED_ROUTES},
            }
        )
    return out


def ratio_of(stats: dict[str, Any], official: bool) -> tuple[float, str]:
    """The larger of median/median and max/max: wall clock when official, CPU time among the other lanes."""
    clock = "wall" if official else "cpu"
    value = max(stats[f"{clock}_median_ratio"], stats[f"{clock}_max_ratio"])
    other = "cpu" if official else "wall"
    note = (
        f"{'벽시계' if official else 'CPU 시간, 잠정'}; 중앙값비 {stats[f'{clock}_median_ratio']:.3f}, "
        f"최대값비 {stats[f'{clock}_max_ratio']:.3f}; {other} 중앙값비 {stats[f'{other}_median_ratio']:.3f}"
    )
    return value, note


def timing_criteria(timing: dict[str, Any]) -> list[common.Criterion]:
    official = bool(timing["official"])
    out: list[common.Criterion] = []
    for case in timing["cases"]:
        where = f"{case['scene']} {case['label']}" + (f", {case['grids']}" if case.get("corner") else "")
        for route, limit, title in (
            ("one", LIMIT_ONE, "전파 1회 + Jones / 스칼라"),
            ("two", LIMIT_TWO, "2 replay / 스칼라"),
        ):
            value, note = ratio_of(case["routes"][route], official)
            out.append(common.Criterion(title, value, limit, "<=", case=where, unit="배", note=note))
        if case.get("corner"):  # a grid no final combination is known to take: its ratio counts, not its time
            continue
        for route in ("one", "two"):
            worst = max(case["routes"][route]["wall_ms"]) / 1e3
            note = f"{case['rounds']}회 최대값" + ("" if official else ", 잠정 단일 스레드, 다른 lane 부하")
            title = f"완성 시간 ({'전파 1회 + Jones' if route == 'one' else '2 replay'})"
            out.append(common.Criterion(title, worst, LIMIT_S, "<=", case=where, unit="s", note=note))
    return out


def timing_controls(timing: dict[str, Any]) -> list[dict[str, Any]]:
    """The limits can fail: the two-replay samples read against ×1.2, doubled replays against ×2.2."""
    official = bool(timing["official"])
    case = next(c for c in reversed(timing["cases"]) if not c.get("corner"))
    value, _ = ratio_of(case["routes"]["two"], official)
    out = [
        {
            "name": f"전파 1회 경로가 몰래 성분별 replay ({case['scene']} {case['label']})",
            "expected": f"시간비 > {LIMIT_ONE}",
            "observed": f"{value:.2f}배",
            "ok": bool(value > LIMIT_ONE),
        }
    ]
    for case in timing["extras"]:
        value, _ = ratio_of(case["routes"]["double"], official)
        out.append(
            {
                "name": f"성분마다 replay 두 번 ({case['scene']} {case['label']})",
                "expected": f"시간비 > {LIMIT_TWO}",
                "observed": f"{value:.2f}배",
                "ok": bool(value > LIMIT_TWO),
            }
        )
    return out


# --- reading the results --------------------------------------------------------------------------------------------


def accuracy_criteria(acc: dict[str, Any]) -> list[common.Criterion]:
    c = common.Criterion
    out: list[c] = []
    bits = acc["bits"]
    out.append(c("스칼라 자기 재현 bit 동일", all(r["scalar_repeats_bits"] for r in bits), True, "=="))
    for key, title in (
        ("y_none_bits", "단일 팔 x = 스칼라 bit 동일 (y None)"),
        ("y_zero_bits", "단일 팔 x = 스칼라 bit 동일 (y 0 필드)"),
    ):
        failed = [f"{r['scene']} {r['label']} {r['arm']}" for r in bits if not r[key]]
        counts, models = sorted({r["reflections"] for r in bits}), sorted({r["model"] for r in bits})
        where = f"{len(bits)}개 팔·장면, 반사 {counts}회, 경로 {models}"
        out.append(c(title, not failed, True, "==", case=where, note="; ".join(failed)))

    rows = acc["v_cases"]

    def worst_of(values: list[tuple[float, str]]) -> tuple[float, str]:
        return max(values, key=lambda item: item[0])

    def labelled(r: dict[str, Any]) -> str:
        return f"{r['scene']} {r['label']}"

    value, where = worst_of([(max(r["two_arm_rel_l2"].values()), labelled(r)) for r in rows])
    out.append(c("두 팔 x·y·45° vs 스칼라 rel L2", value, LIMIT_TWO_ARM, "<=", case=where))
    orth = [(worst_v(numbers), f"{labelled(r)}, {title}") for r in rows for title, numbers in r["orthogonal"].items()]
    value, where = worst_of(orth)
    out.append(c("직교 V (Jones 출력)", value, LIMIT_ORTH_V, "<=", case=where, note="주광선 값: 반올림 크기"))
    value, where = worst_of([(worst_v(r["orthogonal_tilt"]), labelled(r)) for r in rows])
    out.append(c("직교 V (발광점별 기울기)", value, LIMIT_ORTH_V, "<=", case=where, note="실제로 0이 아닌 값"))
    value, where = worst_of([(worst_v(r["orthogonal"]), f"{r['scene']} {r['label']}") for r in acc["two_replay"]])
    out.append(c("직교 V (2 replay, 45° 입력)", value, LIMIT_ORTH_V, "<=", case=where))
    orth_literal = [(r["v_literal_max"], f"{r['scene']} {r['source']}") for r in acc["literal"] if "90" in r["source"]]
    orth_literal += [
        (r["v_literal_max"], f"{r['scene']} {r['source']}") for r in acc["literal"] if "원편광" in r["source"]
    ]
    value, where = worst_of(orth_literal)
    out.append(c("직교 V (3-D 합의 세기만, 팔 위상 4단)", value, LIMIT_ORTH_V, "<=", case=where))
    value, where = worst_of([(row["orthogonal"], f"{name}") for name, row in acc["four_steps"].items()])
    out.append(c("직교 V (실제 거울 4단, 세기 합만)", value, LIMIT_ORTH_V, "<=", case=where))
    value, where = worst_of(
        [
            (abs(row["scalar"] - row["scalar_v_mutual"]) / (0.02 * max(row["scalar_v_mutual"], 0.2)), name)
            for name, row in acc["four_steps"].items()
        ]
    )
    out.append(
        c("실제 거울 4단이 스칼라 V를 재현 (사용률)", value, 1.0, "<=", case=where, note="이 추정기가 V를 본다는 증거")
    )
    value, where = min((r["v_scalar"]["v_mutual"], labelled(r)) for r in rows)
    out.append(
        c("직교 프레임의 스칼라 V", value, V_NOT_VACUOUS, ">=", case=where, note="한도보다 충분히 커야 시험이 유효")
    )
    value, where = worst_of(
        [(row["arm_power_rel_l2"], f"{labelled(r)}, {t}") for r in rows for t, row in r["orthogonal"].items()]
    )
    out.append(c("무손실 소자 뒤 팔 전력 rel L2", value, TOL_ARM_POWER, "<=", case=where))
    sweep = [(e["rel_dev"], f"{labelled(r)}, Δψ = {e['deg']:g}°") for r in rows for e in r["sweep"] if e["deg"] < 90.0]
    value, where = worst_of(sweep)
    out.append(c("V = |cos Δψ|·V_스칼라 편차", value, LIMIT_COS_REL, "<=", case=where))
    usage = [
        (e["usage_ref"], f"{labelled(r)}, Δψ = {e['deg']:g}°")
        for r in rows
        for e in r["sweep"]
        if e["deg"] < 90.0 and "usage_ref" in e
    ]
    if usage:
        value, where = worst_of(usage)
        out.append(c("V = |cos Δψ|·§6.2 기준 사용률", value, 1.0, "<=", case=where, note="허용치 0.02·max(V, 0.2)"))
    margin = [(e["v_mutual"], labelled(r)) for r in rows for e in r["sweep"] if e["deg"] == 89.9]
    value, where = max(margin)
    out.append(
        c("한도 민감도: Δψ = 89.9°의 V", value, LIMIT_ORTH_V, ">", case=where, note="S-S u = 0: 0.1° 어긋나면 한도 위")
    )
    tilt = acc["tilt"]
    value, where = worst_of([(r["rel_dev"], f"a = {r['a_mm']:g} mm") for r in tilt])
    out.append(c("기울기 V vs ⟨α_x²⟩ 편차", value, TOL_TILT_REL, "<=", case=where))
    value, where = worst_of([(r["i_rel_l2"], f"{r['scene']} {r['source']}") for r in acc["literal"]])
    out.append(c("쌍 형식 vs 3-D 합 그대로 rel L2", value, TOL_LITERAL, "<=", case=where))
    value, where = worst_of([(r["v_max_abs_err"], f"{r['scene']} {r['source']}") for r in acc["literal"]])
    out.append(c("픽셀 V: mutual vs 세기만", value, TOL_LITERAL, "<=", case=where))
    for key, title, limit in (
        ("same_45_rel_l2", "45° 입력, 2 replay vs 스칼라 rel L2", LIMIT_45),
        ("same_45_max_abs", "45° 입력, 2 replay vs 스칼라 최대 차/봉우리", LIMIT_45),
        ("one_45_rel_l2", "45° 입력, 전파 1회 vs 스칼라 rel L2", LIMIT_45),
        ("one_45_max_abs", "45° 입력, 전파 1회 vs 스칼라 최대 차/봉우리", LIMIT_45),
        ("cross_rel_l2", "x·y 섞는 팔: 2 replay vs 전파 1회 rel L2", TOL_CROSS),
        ("theta_vs_two_scalars_rel_l2", "x·y 진폭 다름: 2 replay vs 스칼라 2회 합 rel L2", LIMIT_I),
        ("theta_mutual_rel_l2", "x·y 진폭 다름: 2 replay vs 스칼라 2회 합, mutual rel L2", LIMIT_I),
    ):
        value, where = worst_of([(r[key], labelled(r)) for r in acc["two_replay"]])
        out.append(c(title, value, limit, "<=", case=where))
    out.append(c("y 0 필드, 두 팔 전력 bit 동일", all(r["zero_arm_bits"] for r in acc["two_replay"]), True, "=="))
    port_rows = [(r, title, row) for r in acc["ports"] for title, row in r["states"].items()]
    value, where = worst_of([(row["d2_rel_l2_to_scalar"], f"{r['scene']} {title}") for r, title, row in port_rows])
    out.append(c("출구 D2 (홀수 반사) 벡터 vs 스칼라 rel L2", value, LIMIT_TWO_ARM, "<=", case=where))
    value, where = worst_of([(row["power_balance"], f"{r['scene']} {title}") for r, title, row in port_rows])
    out.append(c("두 출구 간섭항 상쇄 (전력 합)", value, TOL_BALANCE, "<=", case=where))
    different = [f"{r['scene']} {r['label']}" for r in acc["rule_y"] if r["m_x"] != r["m_y"]]
    out.append(c("y 성분(θ_y = 0.75 θ)의 규칙 M = x의 M", not different, True, "==", note="; ".join(different)))
    value, where = worst_of([(r["frame_max_abs"], f"{r['scene']} {r['model']}") for r in acc["frames"]])
    out.append(c("체인 기저 vs 파이프라인 Field.frame", value, TOL_BASIS, "<=", case=where, unit="각 성분"))
    value, where = worst_of([(r["conductor_max_abs"], f"{r['scene']} {r['model']}") for r in acc["frames"]])
    out.append(c("체인 vs E′ = −reflect(E) (S-S·S-TS)", value, TOL_BASIS, "<=", case=where))
    value = max(r["conductor_max_abs"] for r in acc["parity"])
    out.append(c("체인 vs E′ = −reflect(E) (거울 1·2·3장)", value, TOL_BASIS, "<=", case="E1b 장면"))
    return out


def proposals_of(acc: dict[str, Any], timing: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"ac42.tol_orthogonal_v": LIMIT_ORTH_V, "ac42.factor_zero": vf.FACTOR_ZERO}
    if timing is not None:
        official = bool(timing["official"])
        for route, key in (("one", "ac38.vector_ratio_one"), ("two", "ac38.vector_ratio_two")):
            out[key] = max(ratio_of(case["routes"][route], official)[0] for case in timing["cases"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--accuracy", action="store_true", help="accuracy and controls, keeping the clock it finds")
    parser.add_argument("--timing", action="store_true", help="the clock, keeping the accuracy it finds")
    args = parser.parse_args(argv)
    official = common.official()
    previous = common.read_result(EXP) or {}
    ckpt = common.checkpoint(EXP)

    kept = (previous.get("params") or {}).get("accuracy")
    if official or args.timing:
        if not kept:
            raise SystemExit("E7: no accuracy part to keep: run with --accuracy first")
        stale = accuracy_on_rule_grids(kept)
        if official and stale:
            raise SystemExit(f"E7: an official run refuses accuracy measured on rule grids: {stale}")
        accuracy, controls = kept, previous["params"]["controls"]
    else:
        accuracy = run_accuracy(ckpt)
        with common.cpu_slots(1):
            controls = run_controls(ckpt)

    timing: dict[str, Any] | None
    timing_field: dict[str, Any] | None
    if args.accuracy:
        old = previous.get("params", {}).get("clock")
        timing, timing_field = old, previous.get("timing")
    else:
        timing, rec = run_timing(ckpt)
        worst = max(timing["cases"], key=lambda row: max(row["routes"]["two"]["wall_ms"]))
        timing_field = rec.timing(
            samples_ms=worst["routes"]["two"]["wall_ms"],
            worst_case=f"{worst['scene']} {worst['label']}, 2 replay",
            threads=timing["threads"],
        )

    a_criteria = accuracy_criteria(accuracy)
    t_criteria = timing_criteria(timing) if timing else []
    t_controls = timing_controls(timing) if timing else []
    negatives = [*controls, *t_controls]
    accuracy_ok = all(item.passed for item in a_criteria) and all(item["ok"] for item in negatives)
    clock_ok = bool(timing) and all(item.passed for item in t_criteria)
    if not accuracy_ok:
        verdict = "사용자 보고"
    elif not (timing and timing["official"]):
        verdict = "미완료"
    else:
        verdict = "합격" if clock_ok else "사용자 보고"

    summary = "정확도·음성 대조 " + ("통과" if accuracy_ok else "실패")
    if timing:
        best = {
            route: max(ratio_of(case["routes"][route], bool(timing["official"]))[0] for case in timing["cases"])
            for route in ("one", "two")
        }
        kind = "공식" if timing["official"] else "잠정"
        summary += f"; {kind} 시간비 최악 전파 1회 + Jones ×{best['one']:.3f}, 2 replay ×{best['two']:.3f}"
    notes = [
        "주광선 값의 직교 V는 구성상 반올림 크기다. "
        "판별력은 Δψ 주사, 발광점 기울기 경로, 2 replay 차, 세기만의 추정기에서 온다.",
        "S-S·S-TS의 두 팔은 반사 수가 같아(2회, 6회) 쌍 인자가 입력 x, y 모두 +1이다. "
        "S-TS는 비평면 경로지만 U자 우회가 편광을 되돌린다. 그래서 벡터는 이 두 장면의 V를 바꾸지 않으며, "
        "부호 결함은 이 장면으로 보이지 않고 체인 대비로만 보인다.",
        "분할기 반사도 거울과 같은 E′ = −reflect(E)로 두었다(계획은 거울만 적었다). r = i√R는 c_a에 그대로 있다. "
        "두 팔 다 분할기 반사가 같거나 짝수 차이인 MZ에서는 이 선택이 결과를 바꾸지 않는다.",
        "반사 수의 홀수 차는 작업 단위로 돌지 않았다(장면에 없다: 체인 단위만). 출구 D2의 1·3회, 5·7회는 차가 짝수다. "
        "비균일 소자도 작업 단위로 돌지 않았다(상수 지도까지만).",
        "Jones 지도 경로는 계획 299행의 정의 평면 판정까지만 구현했고, "
        "그 뒤 광선 방향 대응은 M4 몫이다(주광선 값 + 경고).",
    ]
    frames = accuracy.get("four_step_frames")
    if frames:
        s_s, s_ts = frames["S-S"], frames["S-TS"]
        notes.append(
            f"실제 거울 4단의 프레임: S-S d = {s_s['d_um']:g} µm(u = {s_s['u']:g}), M_A를 {s_s['step_um']:g} µm씩; "
            f"S-TS d = {s_ts['d_um']:g} µm, OPD {s_ts['opd_um']:g} µm, Δ_t를 {s_ts['step_um']:g} µm씩. 4단 모두 프레임 "
            f"중심(k − 1.5), S-TS는 규칙의 N_σ다. 이 lane의 첫 실행(커밋 cc464db)은 프레임에서 앞으로만 밟고 "
            f"N_σ = 7로 고정해 S-TS에서 V가 3.5 % 높았다(사용률 1.76). 간섭 포락선 기울기가 원인이며 test_e7이 "
            f"앞으로만 밟는 쪽을 결함으로 고정한다. d = 400 µm는 이 행에 없다."
        )
    if timing:
        if not timing["official"]:
            notes.append(
                "시간은 cpu_slots(1), 다른 lane이 도는 상태의 잠정값이다. 비율은 CPU 시간을 본다. 판정은 lead drain."
            )
        grids = sorted({case["grids"] for case in timing["cases"] if not case.get("corner")})
        notes.append(f"격자 출처: {grids}")
        for case in timing["cases"]:
            cfg = case["config"]
            size = f"필드 {cfg['field_n'] or '장면'}, 검출 {cfg['det_n'] or '장면'}, N_env {cfg['n_env']}"
            measured = case["routes"]["scalar"]
            notes.append(
                f"측정 조합 {case['scene']} {case['label']}: {size}, 수준 {cfg['levels']}, "
                f"M {measured['m']}, N_σ {measured['n_sigma']}, 노드 {measured['n_nodes']}"
            )
        probe = (timing.get("budget_probe") or {}).get("cases", [])
        for row in probe:
            shown = {route: round(value, 3) for route, value in row["median_ratio"].items()}
            notes.append(f"4 스레드 예산 임시 3회 중앙값비, 슬롯 없음 ({row['scene']} {row['label']}): {shown}")
        for case in timing["extras"]:
            ratios = {
                route: round(ratio_of(case["routes"][route], bool(timing["official"]))[0], 3)
                for route in EXTRA_ROUTES[1:]
            }
            notes.append(f"판정 밖 경로 시간비 ({case['scene']} {case['label']}): {ratios}")
    checked = {
        "u_near": [0.0, 0.5, 1.5, 5.5],
        "u_far": [2.5, 10.5],
        "u_far_clock_only": [5.5, 41.5],
        "clock_grids": "필드 128², 256², 512², 검출 256², 1024², N_env 1, 3, L0, L5, 발광점 25~1755",
        "s_ts_d_um": [0.0, 133.0, 400.0, 1391.0],
        "delta_psi_deg": list(DELTAS_DEG),
        "reflections_per_arm": [1, 2, 3, 5, 6, 7],
        "reflections_chain_level": [1, 2, 3],
        "inputs": ["x", "y(s)", "45°", "원편광 쌍", "x·y 진폭 다름(θ_y = 0.75 θ)", "y 0 필드", "x·y 섞는 팔"],
        "not_checked": "작업 단위의 반사 수 홀수 차(체인 단위만), 비균일 소자(상수 지도만), 초점 근처 광선 방향 대응, "
        "jones_map_degenerate의 작업 경로, 파장판 분산, 편광기·Fresnel, 세 팔 이상, 레이저 광원",
    }
    common.write_detail(EXP, {"accuracy": accuracy, "clock": timing})
    common.write_result(
        EXP,
        verdict,
        summary,
        [*t_criteria, *a_criteria],
        proposals=proposals_of(accuracy, timing),
        negative_controls=negatives,
        checked_range=checked,
        timing=timing_field,
        params={
            "rev": REV,
            "accuracy": {key: value for key, value in accuracy.items()},
            "controls": controls,
            "clock": timing,
        },
        notes_ko=notes,
    )
    print(summary)
    print(f"verdict {verdict}; {common.result_path(EXP)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
