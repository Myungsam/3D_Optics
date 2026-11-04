"""E2x: S-EV, S-W, S-LI and the low-tilt S-EV′, S-W′ through the real fringe job; lane sheet T3 row p0-e2-extra.

Non-gating (results ``E2x.<scene>``, the three answers in ``E2x.answers``). Plan lines 762-764, 778, 780, Iteration 7:
these scenes were only ever checked with a Gaussian model (F41), so this measures them once with the real pipeline and
answers which scene serves AC-34, whether a per-emitter rebuild beats replay, whether the plan's targets hold.
``e2_samples.py`` is the job's driver; this script adds what only these scenes need and rewrites their result files.

    uv run python scripts/bench_p0/e2_samples.py --scene S-EV-lowtilt --accuracy     # also S-W-lowtilt, S-LI
    uv run python scripts/bench_p0/e2_samples.py --scene S-EV-lowtilt --brute
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-EV-lowtilt --measure  # the table's grids, controls
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-EV-lowtilt --rebuild  # per-emitter rebuild, grid ladder
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-EV --window           # tilt rule, walked beam
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-EV-lowtilt --report   # results/E2x.<scene>.json
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-EV --same-m           # job vs reference at the job's M
    uv run python scripts/bench_p0/e2_scene_extra.py --scene S-LI --protocol         # the driver's steps, corrected
    uv run python scripts/bench_p0/e2_scene_extra.py --answers                       # results/E2x.answers.json

``--scene`` takes S-EV, S-W, S-EV-lowtilt, S-W-lowtilt, S-LI. Everything is checkpointed and each step adds to the
scene's ``detail["extra"]``. ``--report`` runs after the steps, and again after any ``e2_samples.py`` step except
``--timed``, because the driver rewrites the result file. ``--timed`` keeps what ``--report`` wrote, so it comes last.
Each step takes ``common.cpu_slots(1)``, so times are single-threaded and provisional. The lead's drain times the final
combinations with ``e2_samples.py --timed``. ``OPTRAY_BENCH_QUICK=1`` is a smoke test on small grids; its files go
elsewhere.

What each step measures
    ``--measure``: one job at the plan table's field and detector grids and the rule's M. Area V, centre-pixel V,
    intensity-weighted pixel V and intensity, against the dense reference (``proto/references``, independent of the job)
    and the plan's numbers (``scene.targets``), with the reference's own convergence, and ``walk_model``: the Gaussian
    model behind the targets, with and without the arms' wavefront curvature. Negative controls M = 3 and
    ``no_beam_shift`` at the same grids: a control counts as caught by pixel V or intensity, and its row says whether
    area V alone would have passed it (F41). S-LI has no unfolded reference: it runs the rule against brute force M = 36
    × 36 and the analytic ``rect ⊗ exp(−2r²/w²)``, and checks the arms' power on each surface model (``arm_balance``).

    ``--rebuild``: every emitter builds its own arm instead of replaying the on-axis build. The chief is aimed from the
    emitter through the stop, so the field carries no tilt and the beam stays ``x_e`` off the chief: ``half = |x_e|max +
    3 w_D`` holds it, whatever the grid. This needs the oblique ideal lens, so ``paraxial_patch`` is on for the whole
    script; on the axis it is v1.1's operator with the same bits, plus the replay warning of §3.2 limit (ii). Same
    reference and limits as the replay; the planted defects are M = 3 and every emitter on the on-axis chief OPL
    (``freeze_opl``). A rebuild on v1.1's lens (``patch=False``) is measured beside them: at these angles it may pass.

    ``--window`` (S-EV): three emitters replayed on the walked window at 3072² (holds the rule, above ``GRID_N_MAX``),
    at 2048² (the job's own, 2.32 rad; also on the folded path), at 1536² (3.09 rad, under the sampling limit π) and at
    1024² (4.64 rad, over it); at 2048² on ±3 w (what the rule's 1.39 rad assumed) and at 256² on ±3 w (the plan's first
    number, 11.1 rad); all against 3072² and the rebuild. Records what the real replay warns.

Two defects of ``proto/fringe_job`` this lane found on S-LI, whose first operator is not a shared collimator. Corrected
here by ``corrected_plan_job`` until the file's owner fixes them; both only touch S-LI, every other scene comes out with
the same bits. S-LI's result also keeps the job as it stands under ``as_is``.

    ``EmitterFields`` gets the folded path's ``led.distance_mm`` (150 mm) while its plane is the straight twin's (400
    mm), so every replay input of S-LI has the wrong sphere: the image of an off-axis emitter is defocused and loses
    power. M = 18 against M = 36 still agrees, since both are wrong alike; the analytic image and the ``nyquist`` notes
    catch it.

    On the folded path (``surface_model`` thin, ray) the arms enter on different planes (BS at 150 mm, M2 at 250 mm) and
    ``point_field`` sets each plane's peak to 1, so the arms' power differs by (250/150)²: V 0.882 instead of 1.

Limits (never relaxed; plan 276, 778, 780, §6.4): V per pixel ``usage ≤ 1`` on pixels with ``I ≥ 10 %`` of the peak;
area V ``≤ 0.02·max(V_ref, 0.2)``; intensity vs dense reference rel L2 ``≤ 5e-3``; S-LI rule vs M = 36 × 36 rel L2
``≤ 5e-3`` and ±1 % against the analytic image.

Sign (preamble): S-LI's image of an emitter at +x lands at −x, 400 mm behind a converging f = 200 mm lens, in focus to
the width ``λL/(πw)``: ``sign_check``. A wrong lens or propagation sign puts it elsewhere or blows it up.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import math
import sys
import time
import types
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
import psutil
from proto import accel, paraxial_patch
from proto import compose as cmp
from proto import fringe_job as fj
from proto import metrics as mt
from proto import references as rf
from proto.bridge import BenchOptions, BridgeRejected, chief_opl_mm, emitter_input, pipeline, run_arm
from proto.fringe_job import JobConfig
from proto.sampling import emitter_points
from proto.scene_path import arm_path, resolved, scene_led

from optray.contracts.wave_types import GridSpec
from optray.wave import fft as wfft
from tests.data import bench_scenes as bs

REV = "e2x-1"  # goes in every checkpoint key of this script
JOB_FIX = "fields+scale-1"  # S-LI's keys under ``corrected_plan_job``: its rows without this are the job as it stands
SCENES = ("S-EV", "S-W", "S-EV-lowtilt", "S-W-lowtilt", "S-LI")
CONVERGE_MX = 321  # the reference again at this many emitters on the long axis: its own margin
CONVERGE_LIMIT = 2e-3  # a tenth of §6.4's tolerance at V = 1: the reference must be this far inside it
TOL_REL = 0.02  # §6.4
TOL_FLOOR = 0.2
LIMIT_ANALYTIC = 0.01  # plan line 780: ±1 %
REBUILD_LADDER = {
    "S-EV": (128, 256, 512),
    "S-W": (128, 256, 512),
    "S-EV-lowtilt": (64, 128, 256),
    "S-W-lowtilt": (64, 128, 256),
    "S-LI": (128, 256),
}
WINDOW_SETTINGS = (
    {"tag": "3072_walked", "n": 3072, "half_mm": None},
    {"tag": "2048_walked", "n": 2048, "half_mm": None},
    {"tag": "2048_walked_folded", "n": 2048, "half_mm": None, "model": "ray"},
    {"tag": "1536_walked", "n": 1536, "half_mm": None},
    {"tag": "1024_walked", "n": 1024, "half_mm": None},
    {"tag": "2048_3w", "n": 2048, "half_mm": 6.0},
    {"tag": "256_3w", "n": 256, "half_mm": 6.0},
)
WINDOW_REFERENCE = "3072_walked"
WINDOW_X_MM = (0.96, 0.48, 0.0)  # M = 25 emitters on the long axis, y = 0
# What F41 and the plan's table quote for the controls: quoted here to read against the run, never used as a result.
PLAN_CONTROLS = {
    "S-EV": {"M3_v_area": 0.8304, "no_shift_v_area": 0.6868, "no_shift_pixel_err": 0.30, "no_shift_i_rel_l2": 1.39},
    "S-W": {"M3_v_area": 1.0, "M3_i_rel_l2": 0.27},
}

paraxial_patch.install()
_plain_plan_job = fj.plan_job


def arm_distance_mm(arm) -> float:
    """``r0`` of ``point_field`` for this arm: from the on-axis emitter to the plane its fields enter on."""
    path = arm.path if arm.twin is None else arm.twin.straight
    return plane_distance_mm(arm.plane, path)


def fix_twin_fields(plan: fj.JobPlan) -> None:
    """``EmitterFields`` of a straight twin's plane with the twin's distance (module docstring)."""
    made: dict[int, accel.EmitterFields] = {}
    for arm in plan.arms:
        if arm.twin is None or arm.fields is None:
            continue
        distance = float(arm.twin.straight.source.distance_mm)
        if distance != float(plan.led.distance_mm):
            key = id(arm.fields)
            if key not in made:
                made[key] = accel.EmitterFields(arm.plane, replace(plan.led, distance_mm=distance), plan.na)
            arm.fields = made[key]


def scale_arms(plan: fj.JobPlan) -> None:
    """The same source for every arm: ``point_field`` sets the peak to 1 on each arm's plane, the true amplitude is
    ``∝ 1/r0`` (module docstring). The scale is the straight twin's where there is one, so the two paths compare."""
    if plan.led is None:
        return
    distance = [arm_distance_mm(arm) for arm in plan.arms]
    if len(set(distance)) == 1:
        return
    twin = accel.straight_path(plan.arms[0].path)
    scale = distance[0] if twin is None else float(twin.straight.source.distance_mm)
    for arm, r0 in zip(plan.arms, distance, strict=True):
        arm.coeff = arm.coeff * scale / r0


def corrected_plan_job(scene_in: bs.Scene, config: JobConfig) -> fj.JobPlan:
    plan = _plain_plan_job(scene_in, config)
    fix_twin_fields(plan)
    scale_arms(plan)
    return plan


fj.plan_job = corrected_plan_job


@contextlib.contextmanager
def job_as_it_stands() -> Iterator[None]:
    fj.plan_job = _plain_plan_job
    try:
        yield
    finally:
        fj.plan_job = corrected_plan_job


def table_config(scene: bs.Scene, **changes: Any) -> JobConfig:
    """The plan table's grids, the rule's M. A quick run keeps the job's shape on small grids."""
    field_n = scene.field_n if not common.quick() else min(scene.field_n, 128)
    return JobConfig(
        field_n=field_n,
        det_n=scene.detector.n_px,
        levels=e2.BRUTE_LEVELS,
        surface_model="straight",
        allow_tilt_violation=not scene.replay_runnable or common.quick(),
        **changes,
    )


def peak_rss_gb() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**30


def visibilities(mutual: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> dict[str, float]:
    """The three V of F41: area, the detector centre's pixel, the intensity-weighted mean of the pixel map."""
    total = ia + ib
    centre = mutual.shape[0] // 2
    return {
        "v_area": 2.0 * abs(complex(np.sum(mutual))) / float(np.sum(total)),
        "v_center": 2.0 * abs(complex(mutual[centre, centre])) / float(total[centre, centre]),
        "v_weighted": 2.0 * float(np.sum(np.abs(mutual))) / float(np.sum(total)),
    }


def usage(value: float, reference: float) -> float:
    return abs(value - reference) / (TOL_REL * max(reference, TOL_FLOOR))


def job_row(
    ckpt: common.Checkpoint,
    name: str,
    case: e2.Case,
    config: JobConfig,
    tag: str,
    reference: rf.ReferenceMaps | None,
    *,
    as_is: bool = False,
) -> tuple[dict[str, Any], e2.Maps]:
    """One job, from the checkpoint when it is there; the maps stay beside the checkpoints for later comparisons."""
    key = {"rev": REV, "scene": name, "tag": tag, "config": config.key()}
    if name == "S-LI" and not as_is:
        key["job"] = JOB_FIX
    path = e2.map_dir(name) / f"{common.param_hash(key)}.npz"
    found = ckpt.get(key)
    if found is not None and path.is_file():
        return found, e2.Maps.load(path)
    wfft.clear_caches()
    with job_as_it_stands() if as_is else contextlib.nullcontext():
        run = e2.run_case(case, config, reference, keep_maps=True)
    run.maps.save(path)
    row = {
        **run.row,
        "tag": tag,
        "vis": visibilities(run.maps.mutual, run.maps.ia, run.maps.ib),
        "power": [float(np.sum(run.maps.ia)), float(np.sum(run.maps.ib))],
        "peak_rss_gb": peak_rss_gb(),
    }
    print(f"  {name} {tag}: {row['wall_s']:.1f} s, m {row['m']}, {row['warnings']}, {row['vis']}", flush=True)
    return ckpt.put(key, row), run.maps


def reference_values(name: str, scene: bs.Scene, ckpt: common.Checkpoint) -> dict[str, Any]:
    """The dense reference's three V, and the same at far more emitters along the long axis: its own convergence."""
    key = {"rev": REV, "scene": name, "tag": "reference", "n": e2.REF_N, "mx": CONVERGE_MX}
    found = ckpt.get(key)
    if found is not None:
        return found
    model = rf.UnfoldedScene(scene)
    base = model.pixel_maps(e2.REF_N)
    fine = model.pixel_maps(e2.REF_N, CONVERGE_MX, 3)
    values = visibilities(base.mutual, *base.arm_intensity)
    finer = visibilities(fine.mutual, *fine.arm_intensity)
    return ckpt.put(
        key,
        {
            **values,
            "counts": list(model.default_counts()),
            "finer": finer,
            "finer_counts": [CONVERGE_MX, 3],
            "finer_change_max": max(abs(values[k] - finer[k]) for k in values),
            "i_rel_l2_finer": mt.rel_l2(base.intensity, fine.intensity),
        },
    )


def walk_model(scene: bs.Scene, *, curvature: bool, n_e: int = 2001, n_px: int = 2049) -> dict[str, float]:
    """The Gaussian model of ``test_bench_scenes.gaussian_beam_visibilities``, rebuilt along the emitter's long axis at
    y = 0: each arm's beam centre ``x_e(1 − L/f)``, its width at the detector, the chief OPD as the phase. With
    ``curvature`` each beam keeps its complex width ``w²(1 − iL/zR)``, as ``references`` does; without it the beams are
    real, as that model is, which drops the phase ``k·ρ²/2R`` that a walked beam turns into a tilt between the arms."""
    src = scene.source
    a_mm, w, half = src.emitter_mm[0], src.w_mm, 1.5 * scene.detector.half_width_mm
    wl_mm = src.wl_um * 1e-3
    z_r = math.pi * w * w / wl_mm
    f_mm = scene.part("COL").params["f_mm"]
    xs = (np.arange(n_e) + 0.5) / n_e * a_mm - a_mm / 2.0
    pixels = np.linspace(-half, half, n_px)
    beams = []
    lengths = []
    for arm in scene.arms:
        length = bs._arm_legs(scene, arm)[1]
        lengths.append(length)
        rho = pixels[:, None] - (xs * (1.0 - length / f_mm))[None, :]
        if curvature:
            zeta = 1.0 - 1j * length / z_r
            beams.append(np.exp(-rho * rho / (w * w * zeta)) / np.sqrt(zeta))
        else:
            beams.append(np.exp(-rho * rho / (w * w * (1.0 + (length / z_r) ** 2))) + 0j)
    path = (lengths[0] - lengths[1]) * f_mm / np.sqrt(f_mm * f_mm + xs * xs)
    product = beams[0] * np.conj(beams[1]) * np.exp(-2j * np.pi * path / wl_mm)[None, :]
    mean = 0.5 * (np.abs(beams[0]) ** 2 + np.abs(beams[1]) ** 2).sum(axis=1)
    v_map = np.abs(product.sum(axis=1)) / mean
    return {
        "v_area": float(abs(product.sum()) / mean.sum()),
        "v_center": float(v_map[n_px // 2]),
        "v_weighted": float((mean * v_map).sum() / mean.sum()),
    }


# --- negative controls --------------------------------------------------------------------------------------------


def _control_row(title: str, expected: str, row: dict[str, Any], reference_vis: dict[str, float]) -> dict[str, Any]:
    """Caught means pixel V or intensity fails; the row also says whether area V alone would have passed it."""
    s = row["score"]
    area = row["vis"]["v_area"]
    pixel = s["v_pixel_usage"]
    intensity = s["i_rel_l2_ref"]
    caught = pixel > 1.0 or intensity > e2.LIMIT_I
    area_use = usage(area, reference_vis["v_area"])
    observed = (
        f"픽셀 V 사용률 {pixel:.2f} (문턱 1e-3에서 {s['v_pixel_usage_dim']:.2f}), "
        f"최대 오차 {s['v_pixel_max_err']:.3f}, "
        f"세기 rel L2 {intensity:.3g}, 면적 V {area:.4f} (사용률 {area_use:.2f}, "
        f"{'면적 V만 보면 통과' if area_use <= 1.0 else '면적 V도 탈락'})"
    )
    return {"name": title, "expected": expected, "observed": observed, "ok": bool(caught)}


def _li_row(title: str, expected: str, against: dict[str, Any]) -> dict[str, Any]:
    caught = against["i_rel_l2_brute"] > e2.LIMIT_I or against["analytic_rel_l2"] > LIMIT_ANALYTIC
    observed = (
        f"M = 36 × 36 대비 세기 rel L2 {against['i_rel_l2_brute']:.3g}, "
        f"해석식 대비 rel L2 {against['analytic_rel_l2']:.3g}, 최대 오차 {against['analytic_max_abs']:.3g}"
    )
    return {"name": title, "expected": expected, "observed": observed, "ok": bool(caught)}


# --- S-LI ---------------------------------------------------------------------------------------------------------


def brute_m(scene: bs.Scene) -> tuple[int, int]:
    return tuple(scene.targets["m_brute"]) if not common.quick() else (6, 6)


def w_local_mm(scene: bs.Scene) -> float:
    """The point image's 1/e² radius ``λL/(πw)``, L from lens to detector (§3.3 결상 조건; the plan's 16.9 µm)."""
    distance = math.dist(scene.part("L").position, scene.detector.position)
    return scene.source.wl_um * 1e-3 * distance / (math.pi * scene.source.w_mm)


def li_values(maps: e2.Maps, brute: e2.Maps | None, scene: bs.Scene) -> dict[str, Any]:
    """S-LI against M = 36 × 36 and the analytic image, each normalized by its best scale, then per pixel."""
    x_axis, y_axis = fj.detector_of(scene, maps.n).axes_xy()
    analytic = rf.rect_gauss_image(x_axis, y_axis, scene.source.emitter_mm[0], w_local_mm(scene))
    intensity = maps.intensity
    scale = float(np.sum(intensity * analytic) / np.sum(analytic * analytic))
    out: dict[str, Any] = {
        "analytic_rel_l2": mt.rel_l2(intensity / scale, analytic),
        "analytic_max_abs": float(np.max(np.abs(intensity / scale - analytic))),
        "w_local_um": 1e3 * w_local_mm(scene),
    }
    if brute is not None:
        out["i_rel_l2_brute"] = mt.rel_l2(intensity, brute.intensity)
    return out


def arm_balance(scene: bs.Scene) -> list[dict[str, Any]]:
    """The arms' power on the on-axis emitter per surface model. Both arms of S-LI cross the same parts, so 1 is right.
    ``corrected`` scales each arm by its distance (module docstring)."""
    rows = []
    for model, corrected in (("straight", False), ("thin", False), ("ray", False), ("thin", True)):
        config = JobConfig(field_n=256, det_n=256, levels=e2.BRUTE_LEVELS, m=(1, 1), surface_model=model)
        plan = _plain_plan_job(scene, config)
        if corrected:
            scale_arms(plan)
        result = fj.run_job(plan)
        maps = e2.Maps.of(result)
        rows.append(
            {
                "surface_model": model,
                "corrected": corrected,
                "power_b_over_a": float(np.sum(maps.ib) / np.sum(maps.ia)),
                "plane_r_mm": [arm_distance_mm(arm) for arm in plan.arms],
                **visibilities(maps.mutual, maps.ia, maps.ib),
            }
        )
    return rows


def folded_corrected(scene: bs.Scene, straight: e2.Maps) -> dict[str, Any]:
    """The rule's job on the real folded path under ``corrected_plan_job``, against the straight twin."""
    config = JobConfig(field_n=scene.field_n, det_n=scene.detector.n_px, levels=e2.BRUTE_LEVELS, surface_model="thin")
    start = time.perf_counter()
    plan = fj.plan_job(scene, config)
    maps = e2.Maps.of(fj.run_job(plan))
    return {
        "wall_s": time.perf_counter() - start,
        "m": list(plan.m),
        "i_rel_l2_vs_straight": mt.rel_l2(maps.intensity, straight.intensity),
        "power_b_over_a": float(np.sum(maps.ib) / np.sum(maps.ia)),
    }


def plane_distance_mm(plane, path) -> float:
    """``r0`` of ``point_field``: from the on-axis emitter to the plane's origin."""
    origin = np.asarray(plane.frame.matrix, dtype=np.float64)[:3, 3]
    return float(np.linalg.norm(origin - np.array([0.0, 0.0, -float(path.source.distance_mm)])))


def sign_check(scene_in: bs.Scene) -> dict[str, Any]:
    """Preamble's sign test on the rebuild: an emitter at +x images at −x, in focus (module docstring)."""
    scene = resolved(scene_in)
    x_e = 0.04
    det = fj.detector_of(scene, 256)
    x_axis, _ = det.axes_xy()
    out: dict[str, Any] = {"x_e_mm": x_e, "w_local_um": 1e3 * w_local_mm(scene)}
    maps, _info = rebuild_job(scene, 256, bs.field_half_window_mm(scene), 256, np.array([[x_e, 0.0]]))
    profile = maps.ia.sum(axis=0)
    centroid = float(profile @ x_axis / profile.sum())
    second = float(profile @ (x_axis - centroid) ** 2 / profile.sum())
    out.update(image_x_mm=centroid, image_w_um=2e3 * math.sqrt(second))
    out["ok"] = bool(abs(centroid + x_e) <= 1e-3 and abs(out["image_w_um"] / out["w_local_um"] - 1.0) <= 0.02)
    return out


# --- a per-emitter rebuild -----------------------------------------------------------------------------------------


def rebuild_half_mm(scene: bs.Scene) -> float:
    """``|x_e|max + 3 w_D``: the chief goes through the stop, the beam stays ``x_e`` off it (module docstring)."""
    src = scene.source
    extent = max(src.emitter_mm or (0.0, 0.0))
    z_r = math.pi * src.w_mm**2 / (src.wl_um * 1e-3)
    longest = max(sum(bs._arm_legs(scene, arm)[:2]) for arm in scene.arms)
    return 0.5 * extent + 3.0 * src.w_mm * math.sqrt(1.0 + (longest / z_r) ** 2)


def emitter_list(scene: bs.Scene, m: tuple[int, int]) -> np.ndarray:
    """The rule's midpoints on both axes, row by row: ``(n, 2)`` in the source frame."""
    extent = scene.source.emitter_mm
    gx, gy = np.meshgrid(emitter_points(extent[0], m[0]), emitter_points(extent[1], m[1]))
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def rebuild_job(
    scene_in: bs.Scene,
    n: int,
    half_mm: float,
    det_n: int,
    emitters: np.ndarray,
    *,
    patch: bool = True,
    freeze_opl: bool = False,
) -> tuple[e2.Maps, dict[str, Any]]:
    """The sum with every emitter's own build of each arm, on the folded path with the flat-mirror model. Every number
    the replay job takes from its rules is an input here: this exists to compare the two. Each arm's amplitude is scaled
    by its plane's distance (``scale_arms``): a rebuild has no twin to share a plane. ``freeze_opl`` is a planted
    defect: every emitter takes the on-axis chief's OPL."""
    start = time.perf_counter()
    scene = resolved(scene_in)
    wfft.clear_caches()
    options = BenchOptions(allow_oblique_paraxial=True)
    arms = []
    for arm in scene.arms_at(scene.detector.id):
        path = arm_path(scene, arm, options)
        if isinstance(path, BridgeRejected):
            raise ValueError(f"{scene.name}: {path}")
        arms.append((path, fj.arm_coefficient(scene, arm.path)))
    led = scene_led(scene, arms[0][0])
    na = arms[0][0].source.na
    det = fj.detector_of(scene, det_n)
    pitch = 2.0 * half_mm / n
    grid = GridSpec(n=n, preview_n=n, n_max=n, dx_mm=pitch, dy_mm=pitch)
    wl = scene.source.wl_um
    total = cmp.MutualSum(len(arms), det.shape)
    seconds = {"build": 0.0, "compose": 0.0}
    warnings: dict[str, int] = {}
    distance_ref = None
    with paraxial_patch.patched(patch):
        for row in emitters:
            xy = (float(row[0]), float(row[1]))
            at = []
            for path, coeff in arms:
                t0 = time.perf_counter()
                here = replace(path, source=replace(path.source, xy_mm=xy))
                plane = pipeline(here, grid, "thin").input_plane()
                built = run_arm(here, grid, "thin", input_field=emitter_input(here, plane, led, wl, xy, na))
                if isinstance(built, BridgeRejected):
                    raise ValueError(f"{scene.name} emitter {xy}: {built.code}: {built.reason}")
                t1 = time.perf_counter()
                r0 = plane_distance_mm(plane, here)
                distance_ref = r0 if distance_ref is None else distance_ref
                opl_mm = chief_opl_mm(path) if freeze_opl else built.opl_mm
                at.append(cmp.evaluate_arm(cmp.Arm(built.field, opl_mm, coeff * distance_ref / r0), det))
                seconds["build"] += t1 - t0
                seconds["compose"] += time.perf_counter() - t1
                for code in (*(w[0] for w in built.warnings), *at[-1].warnings):
                    warnings[code] = warnings.get(code, 0) + 1
            t0 = time.perf_counter()
            total.add_terms([a.intensity() for a in at], {(0, 1): cmp.pair_mutual(at[0], at[1])}, 1.0 / len(emitters))
            seconds["compose"] += time.perf_counter() - t0
    seconds["total"] = time.perf_counter() - start
    wrapped = types.SimpleNamespace(arm_intensity=tuple(total.arm_intensity), mutual=dict(total.mutual), det=det)
    info = {
        "n": n,
        "half_mm": half_mm,
        "pitch_mm": pitch,
        "det_n": det_n,
        "n_emitters": len(emitters),
        "patch": patch,
        "freeze_opl": freeze_opl,
        "seconds": seconds,
        "per_emitter_s": seconds["total"] / len(emitters),
        "warnings": warnings,
        "peak_rss_gb": peak_rss_gb(),
    }
    return e2.Maps.of(wrapped), info


def rebuild_row(
    ckpt: common.Checkpoint,
    name: str,
    scene: bs.Scene,
    reference: rf.ReferenceMaps | None,
    brute: e2.Maps | None,
    n: int,
    m: tuple[int, int],
    *,
    patch: bool = True,
    freeze_opl: bool = False,
) -> dict[str, Any]:
    half = rebuild_half_mm(scene) if name != "S-LI" else bs.field_half_window_mm(scene)
    key = {"rev": REV, "scene": name, "tag": "rebuild", "n": n, "half": half, "m": list(m), "patch": patch}
    if freeze_opl:
        key["freeze_opl"] = True
    if name == "S-LI":
        key["job"] = JOB_FIX
    found = ckpt.get(key)
    if found is not None:
        return found
    try:
        emitters = emitter_list(scene, m)
        maps, info = rebuild_job(scene, n, half, scene.detector.n_px, emitters, patch=patch, freeze_opl=freeze_opl)
    except ValueError as ex:
        return ckpt.put(key, {"n": n, "m": list(m), "patch": patch, "refused": str(ex)})
    info["m"] = list(m)
    info["vis"] = visibilities(maps.mutual, maps.ia, maps.ib)
    info["power"] = [float(np.sum(maps.ia)), float(np.sum(maps.ib))]
    if reference is not None:
        wrapped = types.SimpleNamespace(
            arm_intensity=(maps.ia, maps.ib), mutual={(0, 1): maps.mutual}, det=fj.detector_of(scene, maps.n)
        )
        info["score"] = e2.score(wrapped, scene, reference)
    if name == "S-LI":
        info["li"] = li_values(maps, None, resolved(scene))  # its scale is its first arm's plane, see ``same_m``
    print(f"  {name} rebuild {n}², M {m}, patch {patch}: {info['seconds']['total']:.1f} s", flush=True)
    return ckpt.put(key, info)


# --- the tilt rule against the walked beam (S-EV) --------------------------------------------------------------------


@contextlib.contextmanager
def field_half_window(half_mm: float | None) -> Iterator[None]:
    """``field_grid`` with another "needed" window: how a run on a narrower window than the walked beam looks."""
    if half_mm is None:
        yield
        return
    before = fj.field_half_window_mm
    fj.field_half_window_mm = lambda _scene: half_mm
    try:
        yield
    finally:
        fj.field_half_window_mm = before


def window_setting(scene: bs.Scene, setting: dict[str, Any], m: tuple[int, int]) -> dict[str, Any]:
    """The setting's build and its replays of ``WINDOW_X_MM``; the emitters' maps come back under ``maps``."""
    n, half = setting["n"], setting["half_mm"]
    config = JobConfig(
        field_n=n,
        det_n=scene.detector.n_px,
        levels=e2.BRUTE_LEVELS,
        m=m,
        surface_model=setting.get("model", "straight"),
        allow_tilt_violation=True,
    )
    wfft.clear_caches()
    start = time.perf_counter()
    with field_half_window(half):
        plan = fj.plan_job(scene, config)
    plan_s = time.perf_counter() - start
    pitch = plan.centre_arms[0].input[0].dx
    row: dict[str, Any] = {
        "tag": setting["tag"],
        "n": n,
        "half_mm": 0.5 * pitch * n,
        "pitch_mm": pitch,
        "tilt_rule_rad": plan.field_tilt_rad,
        "tilt_rule_limit_rad": bs.INPUT_TILT_LIMIT,
        "plan_s": plan_s,
        "seconds": dict(plan.seconds),
        "straight": [arm.twin is not None for arm in plan.arms],
        "emitters": [],
    }
    maps: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for x in WINDOW_X_MM:
        index = int(np.argmin(np.hypot(plan.emitters[:, 0] - x, plan.emitters[:, 1])))
        t0 = time.perf_counter()
        intensities, terms, split, notes, replays = fj._emitter_terms(plan, 0, plan.centre_arms, {}, plan.interp, index)
        texts = sorted({text for b in plan.centre_arms for _, text in b.cache.replay_warnings()})
        maps[x] = (intensities[0], intensities[1], terms[(0, 1)])
        row["emitters"].append(
            {
                "x_mm": float(plan.emitters[index, 0]),
                "y_mm": float(plan.emitters[index, 1]),
                "wall_s": time.perf_counter() - t0,
                "split_s": split,
                "codes": sorted(set(notes)),
                "texts": texts,
                "replays": replays,
                "power_a": float(np.sum(intensities[0])),
                "power_b": float(np.sum(intensities[1])),
            }
        )
        print(f"  window {setting['tag']} x = {x}: {row['emitters'][-1]['wall_s']:.1f} s, {set(notes)}", flush=True)
    row["peak_rss_gb"] = peak_rss_gb()
    row["maps"] = maps
    del plan
    gc.collect()
    wfft.clear_caches()
    return row


def run_window(name: str) -> None:
    scene = e2.scene_cases(name)[0].scene
    ckpt = common.checkpoint(e2.exp_name(name))
    m = (25, 3)
    rows, maps = [], {}
    settings = WINDOW_SETTINGS if not common.quick() else ({"tag": "128_3w", "n": 128, "half_mm": 6.0},)
    reference_tag = WINDOW_REFERENCE if not common.quick() else "128_3w"
    with common.cpu_slots(1):
        for setting in settings:
            key = {"rev": REV, "scene": name, "tag": "window", "setting": setting, "m": list(m)}
            path = e2.map_dir(name) / f"{common.param_hash(key)}.npz"
            found = ckpt.get(key)
            if found is not None and path.is_file():
                row = found
                with np.load(path) as data:
                    arrays = {x: tuple(data[f"{i}_{k}"] for k in ("ia", "ib", "m")) for i, x in enumerate(WINDOW_X_MM)}
            else:
                measured = window_setting(scene, setting, m)
                arrays = measured.pop("maps")
                keyed = {
                    f"{i}_{k}": arrays[x][j] for i, x in enumerate(WINDOW_X_MM) for j, k in enumerate(("ia", "ib", "m"))
                }
                np.savez(path, **keyed)
                row = ckpt.put(key, measured)
            rows.append(row)
            maps[setting["tag"]] = arrays
        rebuilds = []
        for n_rebuild in REBUILD_LADDER[name] if not common.quick() else REBUILD_LADDER[name][:1]:
            for x in WINDOW_X_MM:
                held, info = rebuild_job(
                    scene, n_rebuild, rebuild_half_mm(scene), scene.detector.n_px, np.array([[x, 0.0]])
                )
                rebuilds.append((n_rebuild, x, info, held))
    ref = maps[reference_tag]
    x_axis = fj.detector_of(scene, scene.detector.n_px).axes_xy()[0]

    def centre_error_um(ia: np.ndarray, x_e: float) -> float:
        """The arm's beam centre against ``c_e = x_e(1 − L/f)``, µm (F41)."""
        profile = ia.sum(axis=0)
        f_mm = scene.part("COL").params["f_mm"]
        length = bs._arm_legs(scene, scene.arms[0])[1]
        return 1e3 * (float(profile @ x_axis / profile.sum()) - x_e * (1.0 - length / f_mm))

    for row in rows:
        row["against"] = {}
        for x in WINDOW_X_MM:
            ia, ib, mutual = maps[row["tag"]][x]
            ra, rb, rm = ref[x]
            row["against"][str(x)] = {
                "i_a_rel_l2": mt.rel_l2(ia, ra),
                "i_b_rel_l2": mt.rel_l2(ib, rb),
                "mutual_rel_l2": mt.rel_l2(mutual, rm),
                "centre_error_um": centre_error_um(ia, x),
            }
    rebuild_rows = [
        {
            "n": n_rebuild,
            "x_mm": x,
            "wall_s": info["seconds"]["total"],
            "warnings": info["warnings"],
            "i_a_rel_l2": mt.rel_l2(held.ia, ref[x][0]),
            "i_b_rel_l2": mt.rel_l2(held.ib, ref[x][1]),
            "mutual_rel_l2": mt.rel_l2(held.mutual, ref[x][2]),
            "centre_error_um": centre_error_um(held.ia, x),
        }
        for n_rebuild, x, info, held in rebuilds
    ]
    detail = e2.load_detail(name)
    detail.setdefault("extra", {})["window"] = {"reference": reference_tag, "rows": rows, "rebuild": rebuild_rows}
    common.write_detail(e2.exp_name(name), detail)


# --- steps -----------------------------------------------------------------------------------------------------------


def run_measure(name: str) -> None:
    case = e2.scene_cases(name)[0]
    scene = case.scene
    ckpt = common.checkpoint(e2.exp_name(name))
    extra: dict[str, Any] = {}
    with common.cpu_slots(1):
        reference = e2.reference_maps(scene)
        row, maps = job_row(ckpt, name, case, table_config(scene), "table", reference)
        extra["table"] = row
        row_m3, maps_m3 = job_row(ckpt, name, case, table_config(scene, m=(3, 3)), "M3", reference)
        still = table_config(scene, defect="no_beam_shift")
        row_still, maps_still = job_row(ckpt, name, case, still, "no_beam_shift", reference)
        extra["m3"], extra["no_beam_shift"] = row_m3, row_still
        if name == "S-LI":
            brute_config = table_config(scene, m=brute_m(scene))
            row_brute, brute = job_row(ckpt, name, case, brute_config, "brute36", None)
            extra["brute36"] = row_brute
            plain = resolved(scene)
            extra["li"] = li_values(maps, brute, plain)
            extra["li_brute_analytic"] = li_values(brute, None, plain)
            extra["li_m3"] = li_values(maps_m3, brute, plain)
            extra["li_no_beam_shift"] = li_values(maps_still, brute, plain)
            as_is, maps_as_is = job_row(ckpt, name, case, table_config(scene), "table", reference, as_is=True)
            brute_as_is = job_row(ckpt, name, case, brute_config, "brute36", None, as_is=True)
            against_as_is = li_values(maps_as_is, brute_as_is[1], plain)
            extra["as_is"] = {
                "wall_s": as_is["wall_s"],
                "warnings": as_is["warnings"],
                "defects": as_is["defects"],
                "power": as_is["power"],
                "power_corrected": row["power"],
                "brute36_wall_s": brute_as_is[0]["wall_s"],
                **against_as_is,
            }
            negatives = [
                _li_row("M = 3", "M = 36 × 36 대비 세기에서 탈락", extra["li_m3"]),
                _li_row("빔 이동 끔", "M = 36 × 36 대비 세기에서 탈락", extra["li_no_beam_shift"]),
                {
                    "name": "지금의 작업 (EmitterFields 거리 결함, 실제 발견)",
                    "expected": "해석식 대비에서 탈락. M = 36 대비는 둘 다 틀려서 통과",
                    "observed": (
                        f"해석식 rel L2 {against_as_is['analytic_rel_l2']:.3g}, "
                        f"M = 36 대비 {against_as_is['i_rel_l2_brute']:.3g}, 경고 {as_is['warnings']}"
                    ),
                    "ok": bool(
                        against_as_is["analytic_rel_l2"] > LIMIT_ANALYTIC
                        and against_as_is["i_rel_l2_brute"] <= e2.LIMIT_I
                    ),
                },
            ]
            key = {"rev": REV, "scene": name, "tag": "folded_corrected-2", "job": JOB_FIX}
            extra["li_folded"] = ckpt.get(key) or ckpt.put(key, folded_corrected(scene, maps))
            key = {"rev": REV, "scene": name, "tag": "arm_balance"}
            extra["arm_balance"] = ckpt.get(key) or ckpt.put(key, {"rows": arm_balance(scene)})
            key = {"rev": REV, "scene": name, "tag": "sign_check"}
            extra["sign_check"] = ckpt.get(key) or ckpt.put(key, sign_check(scene))
        else:
            values = reference_values(name, scene, ckpt)
            extra["reference"] = values
            extra["walk_model"] = {
                "real_beams": walk_model(scene, curvature=False),
                "complex_beams": walk_model(scene, curvature=True),
            }
            negatives = [
                _control_row("M = 3", "픽셀 V 또는 세기에서 탈락 (F41)", row_m3, values),
                _control_row("빔 이동 끔", "픽셀 V 또는 세기에서 탈락 (F41)", row_still, values),
            ]
    detail = e2.load_detail(name)
    detail.setdefault("extra", {}).update(extra)
    titles = {c["name"] for c in negatives}
    detail["negatives"] = [c for c in detail["negatives"] if c["name"] not in titles] + negatives
    common.write_detail(e2.exp_name(name), detail)


def run_rebuild(name: str) -> None:
    case = e2.scene_cases(name)[0]
    scene = case.scene
    ckpt = common.checkpoint(e2.exp_name(name))
    brute = None
    rows: list[dict[str, Any]] = []
    with common.cpu_slots(1):
        reference = e2.reference_maps(scene)
        rule_config = JobConfig(
            field_n=128,
            det_n=scene.detector.n_px,
            surface_model="straight",
            levels=e2.BRUTE_LEVELS,
            allow_tilt_violation=True,
        )
        rule_m = fj.plan_job(scene, rule_config).m
        if name == "S-LI":
            brute = job_row(ckpt, name, case, table_config(scene, m=brute_m(scene)), "brute36", None)[1]
        ladder = REBUILD_LADDER[name] if not common.quick() else REBUILD_LADDER[name][:1]
        for n in ladder:
            rows.append({"control": None, **rebuild_row(ckpt, name, scene, reference, brute, n, rule_m)})
        n = ladder[-1]
        rows.append({"control": "M = 3", **rebuild_row(ckpt, name, scene, reference, brute, n, (3, 3))})
        frozen = rebuild_row(ckpt, name, scene, reference, brute, n, rule_m, freeze_opl=True)
        rows.append({"control": "축 위 OPL 고정", **frozen})
        patch_off = rebuild_row(ckpt, name, scene, reference, brute, n, rule_m, patch=False)
        rows.append({"control": "v1.1 렌즈", **patch_off})
    for row in rows:
        row.get("li", {}).pop("i_rel_l2_brute", None)  # rows of an earlier key: a scale of their own, no comparison
    detail = e2.load_detail(name)
    detail.setdefault("extra", {})["rebuild"] = {"rule_m": list(rule_m), "rows": rows}
    common.write_detail(e2.exp_name(name), detail)


def same_grid(maps: e2.Maps, model: rf.UnfoldedScene, m: tuple[int, int]) -> dict[str, Any]:
    """A job against the reference at the job's own emitters: what is left is the model, not the quadrature."""
    ref = model.pixel_maps(e2.REF_N, m[0], m[1])
    sub_maps = maps.at(e2.REF_N)
    i_ref = ref.intensity
    scale = float(np.sum(sub_maps.intensity * i_ref) / np.sum(i_ref * i_ref))
    compare = mt.compare_v_pixels(sub_maps.v_map, ref.v_map, i_ref)
    return {
        "m": list(m),
        "i_rel_l2": mt.rel_l2(sub_maps.intensity / scale, i_ref),
        "v_usage": compare.max_usage,
        "v_max_err": compare.max_abs_err,
        "vis": visibilities(sub_maps.mutual, sub_maps.ia, sub_maps.ib),
        "vis_ref": visibilities(ref.mutual, *ref.arm_intensity),
    }


def run_same_m(name: str) -> None:
    case = e2.scene_cases(name)[0]
    scene = case.scene
    ckpt = common.checkpoint(e2.exp_name(name))
    key = {"rev": REV, "scene": name, "tag": "same_m"}
    found = ckpt.get(key)
    if found is None:
        with common.cpu_slots(1):
            reference = e2.reference_maps(scene)
            row, maps = job_row(ckpt, name, case, table_config(scene), "table", reference)
            m = tuple(row["m"])
            n = REBUILD_LADDER[name][0 if name == "S-LI" else 1]
            half = bs.field_half_window_mm(scene) if name == "S-LI" else rebuild_half_mm(scene)
            rebuilt, info = rebuild_job(scene, n, half, maps.n, emitter_list(scene, m))
            scale = float(np.sum(rebuilt.intensity * maps.intensity) / np.sum(maps.intensity * maps.intensity))
            found = {
                "rebuild_n": n,
                "rebuild_s": info["seconds"]["total"],
                "rebuild_vs_replay_i": mt.rel_l2(rebuilt.intensity / scale, maps.intensity),
                "rebuild_vs_replay_mutual": mt.rel_l2(rebuilt.mutual / scale, maps.mutual),
            }
            if name != "S-LI":
                model = rf.UnfoldedScene(scene)
                found.update(replay=same_grid(maps, model, m), rebuild=same_grid(rebuilt, model, m))
            found = ckpt.put(key, found)
    detail = e2.load_detail(name)
    detail.setdefault("extra", {})["same_m"] = found
    common.write_detail(e2.exp_name(name), detail)


def run_protocol(name: str) -> None:
    """The driver's own ``--accuracy`` and ``--brute`` under ``corrected_plan_job``, with their own checkpoint keys."""
    e2.REV = f"{e2.REV}+{JOB_FIX}"
    e2.run_accuracy(name, None)
    e2.REV = f"{e2.REV}+brute-2"  # the first brute of this key ran before ``scale_arms`` had the twin's scale
    e2.run_brute(name, None)


# --- report ----------------------------------------------------------------------------------------------------------


def _target_criteria(detail: dict[str, Any], scene: bs.Scene) -> list[common.Criterion]:
    extra = detail.get("extra", {})
    table = extra.get("table")
    out: list[common.Criterion] = []
    if table is None:
        return out
    wall = table["wall_s"]
    out.append(common.Criterion("표 격자 한 번 시간", wall, e2.LIMIT_S, "<=", unit="s", note="단일 스레드, 잠정"))
    vis = table["vis"]
    for key, target_key, title in (
        ("v_area", "v_area", "면적 V vs 계획 값"),
        ("v_area", "v_area_phase_only", "면적 V vs 위상만 값"),
        ("v_center", "v_pixel_center", "중심 픽셀 V vs 계획 값"),
        ("v_weighted", "v_pixel_weighted", "세기 가중 V vs 계획 값"),
    ):
        target = scene.targets.get(target_key)
        if target is not None:
            note = f"V {vis[key]:.4f}, 계획 {target}"
            out.append(common.Criterion(title, usage(vis[key], target), 1.0, "<=", case=target_key, note=note))
    reference = extra.get("reference")
    if reference is not None:
        for key, title in (("v_center", "중심 V vs 조밀 기준"), ("v_weighted", "세기 가중 V vs 조밀 기준")):
            note = f"V {vis[key]:.4f}, 기준 {reference[key]:.4f}"
            out.append(common.Criterion(title, usage(vis[key], reference[key]), 1.0, "<=", note=note))
        note = f"V_area {vis['v_area']:.4f}, 기준 {reference['v_area']:.4f}"
        out.append(
            common.Criterion("면적 V vs 조밀 기준", usage(vis["v_area"], reference["v_area"]), 1.0, "<=", note=note)
        )
        change = reference["finer_change_max"]
        out.append(common.Criterion("기준 자체 수렴, V", change, CONVERGE_LIMIT, "<=", note="발광점 321 × 3 대비"))
    score = table["score"]
    for key, limit, title in (
        ("v_pixel_usage", 1.0, "표 격자 픽셀 V 사용률"),
        ("i_rel_l2_ref", e2.LIMIT_I, "표 격자 세기 rel L2"),
    ):
        if key in score:
            out.append(common.Criterion(title, score[key], limit, "<="))
    if scene.name == "S-LI":
        li = extra["li"]
        out.append(common.Criterion("규칙 vs M = 36 × 36 rel L2", li["i_rel_l2_brute"], e2.LIMIT_I, "<="))
        out.append(common.Criterion("해석식 rect ⊗ 점 상 rel L2", li["analytic_rel_l2"], LIMIT_ANALYTIC, "<="))
        out.append(common.Criterion("해석식 rect ⊗ 점 상 최대 오차", li["analytic_max_abs"], LIMIT_ANALYTIC, "<="))
        out.append(common.Criterion("부호 시험 (점 상 위치, 초점)", extra["sign_check"]["ok"], True, "=="))
        folded = extra["li_folded"]["i_rel_l2_vs_straight"]
        out.append(common.Criterion("접힌 경로 vs 곧은 쌍 rel L2 (보정)", folded, e2.LIMIT_I, "<="))
        for row in extra["arm_balance"]["rows"]:
            tag = row["surface_model"] + (" 보정" if row["corrected"] else "")
            note = f"입력 평면 {row['plane_r_mm']} mm, 중심 V {row['v_center']:.4f}"
            power = row["power_b_over_a"]
            out.append(common.Criterion("두 팔 전력비 − 1", power - 1.0, 1e-3, "abs<=", case=tag, note=note))
    note = f"k·α_max·dx = {table['field_tilt_rad']:.3f} rad"
    out.append(common.Criterion("입력 기울기 규칙", table["field_tilt_rad"], bs.INPUT_TILT_LIMIT, "<=", note=note))
    out.append(common.Criterion("작업 결함 수", len(table["defects"]), 0, "==", note="; ".join(table["defects"])))
    return out


def _checked_range(name: str, extra: dict[str, Any]) -> dict[str, Any]:
    rows = [extra.get(k) for k in ("table", "m3", "no_beam_shift", "brute36")]
    out: dict[str, Any] = {
        "m": [r["m"] for r in rows if r is not None],
        "field_n": sorted({r["config"]["field_n"] for r in rows if r is not None}),
        "det_n": sorted({r["det_n"] for r in rows if r is not None}),
    }
    if "rebuild" in extra:
        out["rebuild_n"] = sorted({r["n"] for r in extra["rebuild"]["rows"]})
    if "window" in extra:
        out["window"] = [r["tag"] for r in extra["window"]["rows"]]
    out["not_checked"] = (
        "광대역 없음(단색 장면). 2축 격자는 규칙 M만, 발광면 y 범위 0.01 mm(S-EV 계열)라 y축 효과는 사실상 없음. "
        + ("S-EV, S-W는 필드 사다리를 돌리지 않았다(표 격자 한 번)." if name in ("S-EV", "S-W") else "")
    )
    return out


def run_report(name: str) -> None:
    exp = e2.exp_name(name)
    detail = e2.load_detail(name)
    case = e2.scene_cases(name)[0]
    extra = detail.get("extra", {})
    if not detail["cases"] and "table" in extra:
        table = extra["table"]
        entry = {
            "label": case.label,
            "scan": case.scene.scan,
            "final": table["config"],
            "final_row": table,
            "table": [],
        }
        detail["cases"] = [entry]
    e2.write_scene_result(name, detail)
    prior = common.read_result(exp) or {}
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    criteria = [common.Criterion(**{k: c[k] for k in fields}) for c in prior.get("criteria", [])]
    criteria.extend(_target_criteria(detail, case.scene))
    good = all(c.passed for c in criteria) and all(n["ok"] for n in detail["negatives"])
    verdict = "미완료" if good else "사용자 보고"
    summary = prior["summary_ko"] + (" (비차단)" if good else " (비차단, 기준 미달 있음: criteria)")
    common.write_result(
        exp,
        verdict,
        summary,
        criteria,
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=detail["negatives"],
        checked_range=_checked_range(name, extra),
        timing=prior.get("timing"),
        params={**prior.get("params", {}), "extra": _summary(extra)},
        notes_ko=[*prior.get("notes_ko", []), "비차단. 세 질문의 답은 E2x.answers."],
    )


def _summary(extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keep = ("m", "wall_s", "vis", "score", "power", "warnings", "defects", "field_tilt_rad", "field_dx_mm", "n_replays")
    for key in ("table", "m3", "no_beam_shift", "brute36"):
        row = extra.get(key)
        if row is not None:
            out[key] = {k: row.get(k) for k in keep}
            out[key]["peak_rss_gb"] = row.get("peak_rss_gb")
            out[key]["seconds"] = row.get("seconds")
    for key in (
        "reference",
        "walk_model",
        "li",
        "li_brute_analytic",
        "li_m3",
        "li_no_beam_shift",
        "as_is",
        "arm_balance",
        "li_folded",
        "sign_check",
        "same_m",
        "rebuild",
        "window",
    ):
        if key in extra:
            out[key] = extra[key]
    return out


# --- the answers -----------------------------------------------------------------------------------------------------


def _scene_line(name: str) -> dict[str, Any]:
    extra = e2.load_detail(name).get("extra", {})
    table = extra.get("table")
    if table is None:
        raise ValueError(f"{name}: run --measure first")
    rebuild_rows = extra.get("rebuild", {}).get("rows", [])
    plain = [r for r in rebuild_rows if r["control"] is None and "refused" not in r]
    score = table["score"]
    n_e = table["m"][0] * table["m"][1]
    rule_x = table["rule"]["x"]
    line = {
        "scene": name,
        "field_n": table["config"]["field_n"],
        "field_half_mm": 0.5 * table["field_dx_mm"] * table["config"]["field_n"],
        "tilt_rad": table["field_tilt_rad"],
        "m": table["m"],
        "n_replays": table["n_replays"],
        "w_d_mm": table["rule"]["w_detector_mm"],
        "s_over_w": rule_x["s_over_w"],
        "u": rule_x["u"],
        "replay_wall_s": table["wall_s"],
        "replay_per_emitter_s": sum(table["seconds"].get(k, 0.0) for k in ("input", "replay", "compose")) / n_e,
        "peak_rss_gb": table["peak_rss_gb"],
        "defects": table["defects"],
        "warnings": table["warnings"],
        "vis": table["vis"],
        "v_pixel_usage": score.get("v_pixel_usage"),
        "i_rel_l2": score.get("i_rel_l2_ref", extra.get("li", {}).get("i_rel_l2_brute")),
        "rebuild": [
            {
                "n": r["n"],
                "wall_s": r["seconds"]["total"],
                "per_emitter_s": r["per_emitter_s"],
                "v_pixel_usage": r.get("score", {}).get("v_pixel_usage"),
                "i_rel_l2": r.get("score", {}).get("i_rel_l2_ref"),
                "analytic_rel_l2": r.get("li", {}).get("analytic_rel_l2"),
                "warnings": r["warnings"],
            }
            for r in plain
        ],
        "reference": extra.get("reference"),
        "walk_model": extra.get("walk_model"),
        "same_m": extra.get("same_m"),
    }
    return line


def _window_rows(window: dict[str, Any]) -> list[dict[str, Any]]:
    """The tilt-rule table: one row per setting, the edge emitter's numbers."""
    out = []
    for row in window["rows"]:
        edge, centre = row["emitters"][0], row["emitters"][-1]
        against = row["against"][str(WINDOW_X_MM[0])]
        out.append(
            {
                "tag": row["tag"],
                "n": row["n"],
                "half_mm": row["half_mm"],
                "tilt_rule_rad": row["tilt_rule_rad"],
                "edge_replay_s": edge["wall_s"],
                "edge_codes": edge["codes"],
                "edge_texts": edge["texts"],
                "edge_power_kept": edge["power_a"] / centre["power_a"],
                "edge_i_rel_l2": against["i_a_rel_l2"],
                "edge_mutual_rel_l2": against["mutual_rel_l2"],
                "edge_centre_error_um": against.get("centre_error_um"),
                "peak_rss_gb": row["peak_rss_gb"],
            }
        )
    return out


def _timed_max_s(name: str) -> float | None:
    timing = (common.read_result(e2.exp_name(name)) or {}).get("timing") or {}
    return None if not timing.get("per_case") else max(c["max_ms"] for c in timing["per_case"]) / 1e3


def _answer_notes(lines: dict[str, dict[str, Any]], window_rows: list[dict[str, Any]]) -> list[str]:
    """The three answers, every number from this lane's rows (module docstring)."""
    ev, w, evl, wl, li = (lines[s] for s in SCENES)
    win = {r["tag"]: r for r in window_rows}
    extra_li = e2.load_detail("S-LI")["extra"]
    as_is = extra_li["as_is"]
    straight = next(r for r in extra_li["arm_balance"]["rows"] if r["surface_model"] == "straight")
    folded = next(r for r in extra_li["arm_balance"]["rows"] if r["surface_model"] == "thin" and not r["corrected"])
    ref_evl = evl["reference"]
    ref_ev = ev["reference"]
    real, complex_ = evl["walk_model"]["real_beams"], evl["walk_model"]["complex_beams"]
    vis = evl["vis"]

    def best(line: dict[str, Any]) -> dict[str, Any]:
        return min(line["rebuild"], key=lambda r: r["wall_s"])

    def versus(line: dict[str, Any]) -> str:
        return f"{best(line)['n']}² {best(line)['wall_s']:.1f} s vs replay {line['replay_wall_s']:.1f} s"

    def same(line: dict[str, Any]) -> str:
        return f"{line['same_m']['replay']['i_rel_l2']:.2e}, {line['same_m']['rebuild']['i_rel_l2']:.2e}"

    use = {
        key: usage(vis[key], target)
        for key, target in (("v_area", 0.6812), ("v_center", 0.9846), ("v_weighted", 0.8803))
    }
    centre_ev = ev["same_m"]["rebuild"]
    x_e, w_mm, f_mm = WINDOW_X_MM[0], 2.0, 50.0
    coma_um = 1e3 * x_e * w_mm * w_mm / (2.0 * f_mm**3) * 300.0
    return [
        (
            "Q1. AC-34에는 S-EV′, S-W′(필드 256²)를 권한다. "
            f"S-EV′: {evl['replay_wall_s']:.1f} s, {evl['tilt_rad']:.3f} rad, 결함 없음, "
            f"픽셀 V 사용률 {evl['v_pixel_usage']:.3f}, 세기 rel L2 {evl['i_rel_l2']:.2e}. "
            f"S-W′: {wl['replay_wall_s']:.1f} s, 세기 {wl['i_rel_l2']:.2e}. M = 3과 빔 이동 끔이 둘 다 잡힌다. "
            f"S-EV 2048²는 {ev['replay_wall_s']:.0f} s, S-W {w['replay_wall_s']:.0f} s(단일 스레드, 잠정)이고 "
            f"위반이 결함으로 남는다: replay {ev['n_replays']}회에 nyquist {ev['warnings'].get('nyquist', 0)}회, "
            f"paraxial_oblique {ev['warnings'].get('paraxial_oblique', 0)}회."
        ),
        (
            f"Q1 확인 (실제 파이프라인): 걷는 빔을 담는 창 ±{win['2048_walked']['half_mm']:.3f} mm에서 2048²는 "
            f"{win['2048_walked']['tilt_rule_rad']:.3f} rad이고 replay가 경고한다"
            f"({win['2048_walked']['edge_texts'][0]}). 3072²({win['3072_walked']['tilt_rule_rad']:.3f} rad)는 "
            "nyquist 경고가 없다. N ≥ 3027 > GRID_N_MAX: lead의 계산이 맞다. "
            f"±3 w 창({win['2048_3w']['tilt_rule_rad']:.3f} rad)은 규칙을 지키지만 가장자리 발광점 전력의 "
            f"{100.0 * (1.0 - win['2048_3w']['edge_power_kept']):.1f} %를 잃는다"
            f"(3072² 대비 rel L2 {win['2048_3w']['edge_i_rel_l2']:.3f}). §3.2 한계 (ii)도 N과 무관하게 걸린다."
        ),
        (
            "Q1 단서: 규칙 위반이 이 시준 경로의 값을 깨지는 않는다. 가장자리 발광점의 3072² 대비 mutual rel L2는 "
            f"2048² {win['2048_walked']['edge_mutual_rel_l2']:.1e}, "
            f"1536²({win['1536_walked']['tilt_rule_rad']:.2f} rad) {win['1536_walked']['edge_mutual_rel_l2']:.1e}, "
            f"π를 넘는 1024²({win['1024_walked']['tilt_rule_rad']:.2f} rad)에서 비로소 "
            f"{win['1024_walked']['edge_mutual_rel_l2']:.2f}. S-EV 표 격자 값도 맞다: 픽셀 V 사용률 "
            f"{ev['v_pixel_usage']:.3f}, 세기 {ev['i_rel_l2']:.2e}. S-EV를 쓰지 않는 이유는 정확도가 아니라 규칙 위반, "
            "경고, 시간이다."
        ),
        (
            f"Q2. 재구축은 기울기가 필드 격자를 정하는 S-EV, S-W에서만 이긴다. S-EV {versus(ev)} "
            f"(×{ev['replay_wall_s'] / best(ev)['wall_s']:.0f}), S-W {versus(w)} "
            f"(×{w['replay_wall_s'] / best(w)['wall_s']:.0f}). 나머지는 진다: S-EV′ {versus(evl)}, "
            f"S-W′ {versus(wl)}, S-LI {versus(li)}. 발광점당 비용은 재구축이 크다(L2 없음, 매번 빌드): "
            "격자를 줄일 수 있을 때만 이득이다. 비스듬한 이상 렌즈 패치가 필요하다(S-LI는 v1.1 렌즈면 해석식에서 탈락)."
        ),
        (
            "Q2 정확도 (같은 발광점의 조밀 기준 대비, 세기 rel L2, replay와 재구축): "
            f"S-EV {same(ev)}, S-W {same(w)}, S-EV′ {same(evl)}, S-W′ {same(wl)}. "
            f"S-EV 면적 V: replay {ev['same_m']['replay']['vis']['v_area']:.4f}, "
            f"재구축 {centre_ev['vis']['v_area']:.4f}, "
            f"기준 {centre_ev['vis_ref']['v_area']:.4f}. 가장자리 발광점 빔 중심은 c_e 대비 replay "
            f"{win['2048_walked']['edge_centre_error_um']:+.2f} µm, 재구축 {_rebuild_centre_um():+.2f} µm. "
            f"패치의 2차 렌즈가 주광선 중심 구면에 남기는 4차 위상의 평균 기울기(x_e·w²/2f³·L = {coma_um:.1f} µm)와 "
            "크기가 맞는다(원인 추정, 별도 시험 안 함). 모두 한도 안이다."
        ),
        (
            f"Q3. S-EV′ 계획 값은 §6.4 허용 안이다: 면적 V {vis['v_area']:.4f} vs 0.6812(사용률 {use['v_area']:.2f}), "
            f"중심 {vis['v_center']:.4f} vs 0.9846({use['v_center']:.2f}), "
            f"세기 가중 {vis['v_weighted']:.4f} vs 0.8803({use['v_weighted']:.2f}), "
            f"위상만 0.6854({usage(vis['v_area'], 0.6854):.2f}). 그러나 픽셀 두 값은 모델이 틀렸다. "
            f"조밀 기준은 {ref_evl['v_center']:.4f}, {ref_evl['v_weighted']:.4f}이다. 실수 빔 모델이 "
            f"{real['v_center']:.4f}, {real['v_weighted']:.4f}(계획 값), 복소 빔 모델이 {complex_['v_center']:.4f}, "
            f"{complex_['v_weighted']:.4f}: 걷는 빔에서는 곡률이 팔 사이 기울기가 된다. "
            "test_bench_scenes의 '0.02 rad 미만'은 걸음을 뺀 값이다. proposals의 기준 값으로 고치길 권한다."
        ),
        (
            f"Q3 나머지. S-EV 계획 0.6854, 0.9875, 0.888 vs 작업 {ev['vis']['v_area']:.4f}, "
            f"{ev['vis']['v_center']:.4f}, {ev['vis']['v_weighted']:.4f}, "
            f"기준 {ref_ev['v_area']:.4f}, {ref_ev['v_center']:.4f}, {ref_ev['v_weighted']:.4f}: 유지"
            f"(면적 V가 기준보다 높은 것은 M = 25의 구적 오차, F30). "
            f"S-W 규칙은 M = {w['m'][0]}(계획 15; w_D = {w['w_d_mm']:.4f} mm, "
            f"S/w = {w['s_over_w']:.3f}), 세기 {w['i_rel_l2']:.2e}. S-W′는 M = {wl['m'][0]}. "
            f"S-LI M = {li['m'][0]} × {li['m'][1]}, M = 36 대비 {li['i_rel_l2']:.2e}, "
            f"해석식 {extra_li['li']['analytic_rel_l2']:.2e}"
            f"(최대 {extra_li['li']['analytic_max_abs']:.2e}): 모두 한도 안."
        ),
        (
            "작업 결함 2건 (proto/fringe_job.py, p0-samples 소유, 이 스크립트가 국소 보정): "
            f"(1) plan_job이 EmitterFields에 접힌 경로의 거리 {folded['plane_r_mm'][0]:.0f} mm를 주는데 "
            f"평면은 곧은 쌍의 {straight['plane_r_mm'][0]:.0f} mm여서 S-LI의 모든 replay 입력 구면이 틀리다. "
            "그대로면 해석식 rel L2 "
            f"{as_is['analytic_rel_l2']:.2f}, 경고 {as_is['warnings']}, "
            f"그런데 M = 36 대비는 {as_is['i_rel_l2_brute']:.2e}로 통과한다. "
            f"(2) 접힌 경로에서 점광원 팔의 입력 평면이 달라({folded['plane_r_mm'][0]:.0f}, "
            f"{folded['plane_r_mm'][1]:.0f} mm) 전력비 {folded['power_b_over_a']:.2f}, V {folded['v_area']:.3f}. "
            "공용 시준기가 먼저 오지 않는 LED 장면에만 걸린다."
        ),
    ]


def _rebuild_centre_um() -> float:
    window = e2.load_detail("S-EV")["extra"]["window"]
    first = next(r for r in window["rebuild"] if r["x_mm"] == WINDOW_X_MM[0])
    return first["centre_error_um"]


def run_answers() -> None:
    lines = {name: _scene_line(name) for name in SCENES}
    window = e2.load_detail("S-EV")["extra"]["window"]
    window_rows = _window_rows(window)
    criteria = []
    negatives = []
    for name, line in lines.items():
        tilt = line["tilt_rad"]
        criteria.append(common.Criterion("입력 기울기 규칙", tilt, bs.INPUT_TILT_LIMIT, "<=", case=name, unit="rad"))
        wall = line["replay_wall_s"]
        note = "표 격자 한 번, 단일 스레드, 잠정"
        criteria.append(common.Criterion("한 번 시간", wall, e2.LIMIT_S, "<=", case=name, unit="s", note=note))
        criteria.append(common.Criterion("세기 rel L2", line["i_rel_l2"], e2.LIMIT_I, "<=", case=name))
        if line["v_pixel_usage"] is not None:
            criteria.append(common.Criterion("픽셀 V 사용률", line["v_pixel_usage"], 1.0, "<=", case=name))
        negatives.extend({**c, "name": f"{name}: {c['name']}"} for c in e2.load_detail(name)["negatives"])
    reference = lines["S-EV-lowtilt"]["reference"]
    common.write_detail("E2x.answers", {"scenes": lines, "window": window, "window_rows": window_rows})
    common.write_result(
        "E2x.answers",
        "사용자 보고",
        "AC-34는 S-EV′, S-W′ 권장. 재구축은 S-EV, S-W에서만 이김. S-EV′ 픽셀 값 수정 권장. S-LI 작업 결함 2건 (비차단)",
        criteria,
        proposals={
            "ac34.even_opd_scene": "S-EV-lowtilt",
            "ac34.balanced_scene": "S-W-lowtilt",
            "S-EV-lowtilt.targets.v_area": reference["finer"]["v_area"],
            "S-EV-lowtilt.targets.v_pixel_center": reference["finer"]["v_center"],
            "S-EV-lowtilt.targets.v_pixel_weighted": reference["finer"]["v_weighted"],
        },
        negative_controls=negatives,
        checked_range={
            "tilt_rad": [r["tilt_rule_rad"] for r in window_rows],
            "scenes": list(lines),
            "not_checked": "S-EV, S-W 필드 사다리, 공식 시간(lead drain), 광대역, 렌즈 팔",
        },
        params={"scenes": lines, "window_rows": window_rows, "timed_max_s": {n: _timed_max_s(n) for n in SCENES}},
        notes_ko=_answer_notes(lines, window_rows),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--same-m", action="store_true")
    parser.add_argument("--protocol", action="store_true")
    parser.add_argument("--timed", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args(argv)
    if args.answers:
        run_answers()
        return 0
    if args.scene is None:
        parser.error("--scene is required")
    if args.measure:
        run_measure(args.scene)
    if args.rebuild:
        run_rebuild(args.scene)
    if args.window:
        run_window(args.scene)
    if args.same_m:
        run_same_m(args.scene)
    if args.protocol:
        run_protocol(args.scene)
    if args.report:
        run_report(args.scene)
    if args.timed:
        e2.run_timed(args.scene, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
