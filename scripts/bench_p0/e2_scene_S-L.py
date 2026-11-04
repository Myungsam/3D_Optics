"""E2 S-L: what only this scene needs on top of the driver (plan lines 406, 757, 780; lane sheet T3, row p0-e2-sl).

Run the driver first, then this; everything is checkpointed and resumes::

    uv run python scripts/bench_p0/e2_samples.py --scene S-L --accuracy
    uv run python scripts/bench_p0/e2_samples.py --scene S-L --negatives
    uv run python scripts/bench_p0/e2_samples.py --scene S-L --scans
    uv run python scripts/bench_p0/e2_samples.py --scene S-L --brute
    uv run python scripts/bench_p0/e2_samples.py --scene S-L --direct
    uv run python scripts/bench_p0/e2_scene_S-L.py          # folds what follows into results/E2.S-L.json

A later ``--accuracy``, ``--negatives``, ``--scans``, ``--brute`` or ``--direct`` rewrites ``E2.S-L.json`` without
these: run this again after them. ``--timed`` keeps them. ``--fresh`` empties this script's checkpoint. The whole script
takes a couple of minutes, so it has no quick mode.

Why a driver run is not enough here. S-L is a laser (N_σ = 1) with no extent (M = 1 × 1), so the protocol has two
factors left and its ladder stops at field 128², detector 256² whether or not the scene could go lower. The §6 reference
does not cover a lens arm, so the driver judges intensity against its own base and against ``--brute``, and ``--brute``
differs from the final combination only by how the air arm is built. So this script adds:

- ``ladder``: the protocol's rungs carried past the driver's bottom until they fail, and one rung above the base (field
  1024²), so the margin of the final combination is a measured number. ``against`` adds the complex ``mutual``: total
  intensity sees a phase error only through the sine of the piston.
- ``drift_section``: is the base a converged point? Field grids up to 2048², each arm's on-axis phase against its
  paraxial Gaussian, the independent model, the change from 512²; and smaller beams on the same grids, which tells N
  from the input pitch. The lens arm drifts above 512² on the route that warns ``fresnel_invalid``; it is measured and
  reported here, not fixed (preamble rule 1).
- ``grid_truth``: what each arm really ran on. ``FringeResult.warnings`` does not hold build warnings, and a laser's
  grid may be promoted (``GridSpec.n_max``), so a rung's label is not its grid.
- The detector rungs below the driver's: ``e2_samples.detector_row``, from the base map with no job.
- ``model_maps``: an independent reference for the intensity, no ``optray`` in it: rays from the kernel of
  ``tests/unit/infra/test_bench_scenes.py`` (OPL, energy along rays) times the paraxial Gaussian of the ray matrix taken
  from that kernel. A cross-check, not a gate: the plan names no such reference, and p0-e1e owns the phase map.
- ``four_step_of``: plan line 645's cross-check of ``mutual`` by real M_B moves, on the final grids (E1e runs it on the
  scene's grids).
- Controls. The driver's thin-lens control judges V; these judge each estimator the result leans on.
- ``l3_section``: L3 on this scene (plan line 284, F26, RK20). It is off because there is no band; the job's own rule
  (``JobConfig.l3_rule``) on the same geometry with a band is measured too, with a control where F26's excursion is
  known not to vanish.
- The flats-facing variant through the same protocol: not gating, the plan's S-L is convex-facing (line 757).
- ``tilt_range``: M_B tilt, the plan's "필요 시", at 0.5 and 2 mrad: the final grids against that frame's own base.

Not checked: M² ≠ 1, lens decentre (E1e's range), detector D2, Fresnel losses.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
from numpy.typing import NDArray
from proto import fringe_job
from proto import metrics as mt
from proto.bridge import run_arm, with_wavelength
from proto.fringe_job import GridRuleViolation, JobConfig, plan_job, run_scene
from proto.scene_path import resolved

from tests.data import bench_scenes as bs
from tests.data.bench_scenes import Scene
from tests.unit.infra import test_bench_scenes as kernel

F64 = NDArray[np.float64]

NAME = "S-L"
EXP = e2.exp_name(NAME)
CKPT = f"{EXP}.checks"
REV = "sl-2"  # goes in every checkpoint key
FIELD_RUNGS = (256, 128, 96, 64, 48, 32, 24, 16)
DET_RUNGS = (512, 256, 128, 64, 32)
FIELD_ABOVE = 1024
TRUTH_FIELDS = (32, 64, 128, 256, 512)
TILTS_MRAD = (0.5, 2.0)
GAP_ERRORS_MM = (0.02, 0.05, 0.1, 0.2, 0.5)
BANDS_UM = (0.001, 0.005, 0.03)
BAND_NODES = (1, 3)
DRIFT_FIELDS = (128, 256, 512, 1024, 1536, 2048)
DRIFT_REFERENCE = 512
SMALL_BEAMS_MM = (0.5, 0.25)
SMALL_BEAM_FIELDS = (128, 256, 512, 1024)
RINGS_W = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # ring edges in beam radii, for the shape of a phase change
LUT_LEVELS = frozenset({"L1", "L2", "L3", "L4"})
LIT_RULE = 1e-3  # both arms at least this × their peak: the pixels of the L3 test (plan line 268)
V_TOL = 0.02


def cached(ckpt: common.Checkpoint, key: dict[str, Any], make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    found = ckpt.get(key)
    return found if found is not None else ckpt.put(key, make())


def v_of(maps: e2.Maps) -> float:
    return mt.v_mutual(maps.mutual, maps.ia, maps.ib)


def against(run: e2.Maps, base: e2.Maps) -> dict[str, float]:
    """The driver's ``change_from`` plus the complex ``mutual`` and its phase, on the coarser grid's pixels."""
    out = e2.change_from(run, base)
    n = min(run.n, base.n)
    a, b = run.at(n), base.at(n)
    weight = np.abs(b.mutual)
    phase = np.angle(a.mutual * np.conj(b.mutual))
    out["mutual_rel_l2"] = mt.rel_l2(a.mutual, b.mutual)
    out["phase_rms_rad"] = math.sqrt(float(np.sum(weight * phase * phase) / np.sum(weight)))
    return out


# --- ladder ---------------------------------------------------------------------------------------------------------


def _passes_full(change: dict[str, float]) -> bool:
    fine = change.get("area_usage", 0.0) <= 1.0 and change["v_usage"] <= 1.0
    return fine and change["i_rel_l2"] <= e2.LIMIT_I


def rung(scene: Scene, config: JobConfig, base: e2.Maps, label: str) -> dict[str, Any]:
    """One job against the base. A grid the job refuses is a row with ``refused``."""
    try:
        result = run_scene(scene, config)
    except (GridRuleViolation, ValueError) as ex:
        return {"label": label, "field_n": config.field_n, "det_n": config.det_n, "refused": str(ex)}
    maps = e2.Maps.of(result)
    change = against(maps, base)
    row: dict[str, Any] = {
        "label": label,
        "field_n": config.field_n,
        "det_n": result.det.nx,
        "wall_s": result.seconds["total"],
        "warnings": result.warnings,
        "defects": list(result.defects),
        "v_mutual": v_of(maps),
        **change,
        "passes_quarter": e2.passes_quarter(change),
        "passes_full": _passes_full(change),
    }
    target = scene.targets.get("v_ray")
    if target is not None:
        row["v_dev"] = abs(row["v_mutual"] - target) / target
    return row


def ladder(tag: str, scene: Scene, base: JobConfig, final: JobConfig, ckpt: common.Checkpoint) -> dict[str, Any]:
    """The driver's rungs, its bottom and past it, one rung above the base, and the final combination against that."""
    memo: list[e2.Maps] = []

    def base_maps() -> e2.Maps:
        if not memo:
            memo.append(e2.Maps.of(run_scene(scene, base)))
        return memo[0]

    def row(config: JobConfig, label: str, against_maps: Callable[[], e2.Maps] = base_maps) -> dict[str, Any]:
        key = {"rev": REV, "kind": "ladder", "tag": tag, "against": against_maps.__name__, "config": config.key()}
        out = cached(ckpt, key, lambda: rung(scene, config, against_maps(), label))
        print(f"  {tag} {label}: {_line(out)}", flush=True)
        return out

    def det_row(n: int) -> dict[str, Any]:
        def make() -> dict[str, Any]:
            out = e2.detector_row(base_maps(), n)
            quarter, full = e2.passes_quarter(out["change"]), _passes_full(out["change"])
            return {"label": f"det_n={n}", **out, "passes_quarter": quarter, "passes_full": full}

        out = cached(ckpt, {"rev": REV, "kind": "det", "tag": tag, "n": n, "base": base.key()}, make)
        print(f"  {tag} det_n={n}: {_line(out)}", flush=True)
        return out

    rows = [row(replace(base, field_n=v), f"field_n={v}") for v in FIELD_RUNGS]
    rows += [det_row(v) for v in DET_RUNGS]
    above = replace(base, field_n=FIELD_ABOVE)
    finest = row(above, f"field_n={FIELD_ABOVE}")
    final_row = row(final, "final")

    def finest_maps() -> e2.Maps:
        return e2.Maps.of(run_scene(scene, above))

    return {
        "rows": rows,
        "above_base": finest,
        "final_vs_base": final_row,
        "final_vs_finest": row(final, "final vs finest", finest_maps),
    }


def _line(row: dict[str, Any]) -> str:
    if "refused" in row:
        return f"refused: {row['refused'][:120]}"
    if row.get("no_job"):
        change, other = row["change"], row["other_kernels"]
        return (
            f"no job: dI={change['i_rel_l2']:.2e} dV={change['v_usage']:.2e} area={change['area_usage']:.2e} "
            f"bilinear={other['i_rel_l2_bilinear']:.2e} fourier={other['i_rel_l2_fourier']:.2e}"
        )
    return (
        f"det={row['det_n']} wall={row['wall_s']:.2f}s dI={row['i_rel_l2']:.2e} dV={row['v_usage']:.3f} "
        f"dM={row['mutual_rel_l2']:.2e} phase={row['phase_rms_rad']:.2e} V={row['v_mutual']:.5f} "
        f"warn={row['warnings']} defects={row['defects']}"
    )


def walk_summary(rows: list[dict[str, Any]], factor: str) -> dict[str, Any]:
    """Lowest rung of this factor that holds the ¼ rule and the full limit, before the first that does not."""
    mine = sorted((r for r in rows if r["label"].startswith(factor)), key=lambda r: -int(r["label"].split("=")[1]))
    out: dict[str, Any] = {
        "lowest_quarter": None,
        "lowest_full": None,
        "first_quarter_fail": None,
        "first_full_fail": None,
    }
    for r in mine:
        value = int(r["label"].split("=")[1])
        quarter, full = r.get("passes_quarter", False), r.get("passes_full", False)
        if quarter and out["first_quarter_fail"] is None:
            out["lowest_quarter"] = value
        elif not quarter and out["first_quarter_fail"] is None:
            out["first_quarter_fail"] = value
        if full and out["first_full_fail"] is None:
            out["lowest_full"] = value
        elif not full and out["first_full_fail"] is None:
            out["first_full_fail"] = value
    return out


# --- what each arm really ran on ------------------------------------------------------------------------------------


def grid_truth(scene: Scene, field_n: int, det_n: int) -> dict[str, Any]:
    plan = plan_job(scene, JobConfig(field_n=field_n, det_n=det_n, surface_model="straight"))
    arms = []
    for arm, built in zip(plan.arms, plan.centre_arms, strict=True):
        field = built.field
        arms.append(
            {
                "label": arm.label,
                "model": arm.model,
                "straight": arm.twin is not None,
                "shape": list(field.u.shape),
                "dx_mm": float(field.dx),
                "half_window_mm": 0.5 * field.u.shape[1] * float(field.dx),
                "representation": field.representation,
                "opl_mm": float(built.opl_mm),
                "warnings": [list(w) for w in built.warnings],
            }
        )
    return {
        "field_n": field_n,
        "det_n": plan.det.nx,
        "n_max": plan.grid.n_max,
        "auto_promote": plan.grid.auto_promote,
        "tilt_rad": plan.field_tilt_rad,
        "nyquist_px_per_fringe": None if plan.nyquist is None else plan.nyquist.px_per_fringe,
        "arms": arms,
    }


# --- independent reference: rays and the paraxial Gaussian ------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ArmRays:
    """Parallel rays from the waist plane through one arm, in the kernel of ``test_bench_scenes``. ``matrix``: A, B, C,
    D along the source's y, the bench's out-of-plane z, which no mirror of this scene turns over."""

    r_in: F64
    r_out: F64
    opl_mm: F64
    matrix: tuple[float, float, float, float]


def arm_rays(scene: Scene, arm: bs.Arm, n: int = 641) -> ArmRays:
    surfs = kernel.build_surfaces(scene, unbounded_detector=True)
    src, det = scene.source, scene.detector
    _, ey, ez = kernel.source_frame(src)

    def leaf(start: tuple, direction: tuple) -> kernel.Leaf:
        return next(x for x in kernel.trace(surfs, start, direction) if x.path == arm.path)

    rows = []
    for r in np.linspace(1e-4, 3.2, n) * src.w_mm:
        hit = leaf(kernel._step(src.position, float(r), ey), ez)
        rows.append((float(r), kernel._dist(hit.q, det.position), hit.opl))
    r_in, r_out, opl = (np.array(col) for col in zip(*rows, strict=True))
    h, theta = 1e-3, 1e-5
    parallel = leaf(kernel._step(src.position, h, ey), ez)
    tilted = leaf(src.position, kernel._hat(kernel._step(ez, theta, ey)))
    a = kernel._dot(kernel._sub(parallel.q, det.position), ey) / h
    c = kernel._dot(parallel.d, ey) / h
    b = kernel._dot(kernel._sub(tilted.q, det.position), ey) / theta
    d = kernel._dot(tilted.d, ey) / theta
    return ArmRays(r_in, r_out, opl, (a, b, c, d))


def gaussian_after(matrix: tuple[float, float, float, float], q0: complex) -> tuple[complex, complex]:
    """``(1/(A + B/q0), q)`` of a TEM00 behind a ray matrix, D18: ``g(r) = amp·exp(−i·k·r²/(2q))``, ``q0 = i·zR``."""
    a, b, c, d = matrix
    return 1.0 / (a + b / q0), (a * q0 + b) / (c * q0 + d)


def sign_test() -> dict[str, Any]:
    """Preamble rule: a converging f = 100 mm lens focuses at +100 mm, by this module's own formula, and its
    transmission is ``exp(+i·k0·r²/2f)``."""
    wl_mm, w0, f = 0.6328e-3, 5.0, 100.0
    q0 = 1j * math.pi * w0 * w0 / wl_mm
    z = np.linspace(50.0, 150.0, 2001)
    amp = np.array([abs(gaussian_after((1.0 - s / f, s, -1.0 / f, 1.0), q0)[0]) for s in z])
    focus = float(z[int(np.argmax(amp))])
    k0, r = 2.0 * math.pi / wl_mm, 0.1
    _, q_lens = gaussian_after((1.0, 0.0, -1.0 / f, 1.0), q0)
    ratio = np.exp(-1j * k0 * r * r / (2.0 * q_lens)) / np.exp(-1j * k0 * r * r / (2.0 * q0))
    phase = float(np.angle(ratio))
    expected = k0 * r * r / (2.0 * f)
    return {"focus_mm": focus, "phase_rad": phase, "expected_rad": expected, "ok": abs(focus - f) <= 0.1}


def model_maps(scene: Scene, n: int, *, diffraction: bool = True, focus_pi: bool = True) -> e2.Maps:
    """``U = norm·g(r)·scale(r)·exp(−i·k0·OPL(r))`` per arm on the detector pixels, with no ``optray`` in it.

    ``OPL(r)`` and the energy along rays are the kernel's, ``g`` the paraxial Gaussian of its ray matrix, ``scale`` what
    the real rays add to the paraxial ray limit. Planted: ``diffraction=False`` drops the free walk (the plain ray
    picture, R1 of E1e), ``focus_pi=False`` the π of a beam that crosses a focus."""
    src, det = scene.source, scene.detector
    wl_mm = src.wl_um * 1e-3
    k0 = 2.0 * math.pi / wl_mm
    w0 = src.w_mm
    q0 = 1j * math.pi * w0 * w0 / wl_mm
    first = next(p for p in scene.parts if p.id == "BS1").position
    norm = abs(1.0 + kernel._dist(src.position, first) / q0)  # the bridge's input has peak 1 on the input plane
    axis = (np.arange(n) - n // 2) * (2.0 * det.half_width_mm / n)
    r = np.hypot(axis[None, :], axis[:, None])
    fields = []
    for arm in scene.arms_at(det.id):
        rays = arm_rays(scene, arm)
        a = rays.matrix[0]
        amp, q = gaussian_after(rays.matrix, q0)
        if not focus_pi:
            amp = amp * math.copysign(1.0, a)
        if diffraction:
            g = amp * np.exp(-1j * k0 * r * r / (2.0 * q))
        else:
            g = (math.copysign(1.0, a) if focus_pi else 1.0) * np.exp(-r * r / (w0 * w0))
        ray_i = np.exp(-2.0 * rays.r_in**2 / w0**2) * rays.r_in * np.gradient(rays.r_in)
        ray_i = ray_i / (rays.r_out * np.gradient(rays.r_out))
        par_i = np.exp(-2.0 * rays.r_out**2 / (a * a * w0 * w0)) / (a * a)
        scale = np.interp(r, rays.r_out, np.sqrt(ray_i / par_i))
        opl = np.interp(r, rays.r_out, rays.opl_mm)
        fields.append(0.5j * norm * g * scale * np.exp(-1j * k0 * opl))  # BS1, BS2: one R and one T on either arm
    ia, ib = np.abs(fields[0]) ** 2, np.abs(fields[1]) ** 2
    return e2.Maps(ia, ib, fields[0] * np.conj(fields[1]), n)


def model_row(maps: e2.Maps, model: e2.Maps) -> dict[str, float]:
    return {
        "ia_rel_l2": mt.rel_l2(maps.ia, model.ia),
        "ib_rel_l2": mt.rel_l2(maps.ib, model.ib),
        "i_rel_l2": mt.rel_l2(maps.intensity, model.intensity),
        "mutual_rel_l2": mt.rel_l2(maps.mutual, model.mutual),
        "v_model": v_of(model),
        "v_job": v_of(maps),
        "v_dev_model": abs(v_of(maps) - v_of(model)) / v_of(model),
    }


def ray_section(scene: Scene) -> dict[str, Any]:
    """The pinned ``v_ray`` re-measured, and whether both kernels put the lenses in one place."""
    ours, theirs = resolved(scene), kernel.resolved(scene)
    gaps = {}
    for p, q in zip(ours.parts, theirs.parts, strict=True):
        gaps[p.id] = kernel._dist(p.position, q.position)
    return {
        "v_ray_live": kernel.mutual_v_estimate(theirs),
        "v_ray_pinned": scene.targets["v_ray"],
        "part_gap_mm_max": max(gaps.values()),
        "opl_a_mm": float(arm_rays(ours, ours.arms[0]).opl_mm[0]),
        "opl_b_mm": float(arm_rays(ours, ours.arms[1]).opl_mm[0]),
    }


# --- is the base a converged point? ----------------------------------------------------------------------------------


def on_axis_phase(built: Any, expected: complex) -> tuple[float, float]:
    """One arm's on-axis field on its own grid against its paraxial Gaussian: ``(phase error in rad, |u|)``."""
    u = np.asarray(built.field.u)
    value = complex(u[u.shape[0] // 2, u.shape[1] // 2])
    return float(np.angle(value * np.conj(expected))), abs(value)


def drift_rows(scene: Scene, fields: tuple[int, ...], det_n: int) -> list[dict[str, Any]]:
    """One job per field grid: what the lens arm ran on, both arms' on-axis phase, the independent model, the change
    from the grid ``DRIFT_REFERENCE``: its piston, what is left, and the mean over rings, which show the shape."""
    still = resolved(scene)
    src = still.source
    q0 = 1j * math.pi * src.w_mm * src.w_mm / (src.wl_um * 1e-3)
    expected = [gaussian_after(arm_rays(still, arm).matrix, q0)[0] for arm in still.arms_at(still.detector.id)]
    model = model_maps(still, det_n)
    axis = (np.arange(det_n) - det_n // 2) * (2.0 * still.detector.half_width_mm / det_n)
    r = np.hypot(axis[None, :], axis[:, None]) / src.w_mm
    maps: dict[int, e2.Maps] = {}
    rows = []
    for field in fields:
        start = time.perf_counter()
        plan = plan_job(still, JobConfig(field_n=field, det_n=det_n, levels=e2.BRUTE_LEVELS, surface_model="straight"))
        maps[field] = e2.Maps.of(fringe_job.run_job(plan))
        lens, air = plan.centre_arms
        err_a, abs_a = on_axis_phase(lens, expected[0])
        err_b, abs_b = on_axis_phase(air, expected[1])
        rows.append(
            {
                "field_n": field,
                "wall_s": time.perf_counter() - start,
                "a_shape": list(lens.field.u.shape),
                "a_dx_mm": float(lens.field.dx),
                "a_warnings": sorted({w[0] for w in lens.cache.warnings}),
                "a_on_axis_err_rad": err_a,
                "b_on_axis_err_rad": err_b,
                "a_abs": abs_a,
                "b_abs": abs_b,
                "a_abs_paraxial": abs(expected[0]),
                "b_abs_paraxial": abs(expected[1]),
                "vs_model": model_row(maps[field], model),
            }
        )
        print(f"  drift w0={src.w_mm} {field}: {rows[-1]}", flush=True)
    base = maps[DRIFT_REFERENCE]
    weight = np.abs(base.mutual)
    for row in rows:
        run = maps[row["field_n"]]
        phase = np.angle(run.mutual * np.conj(base.mutual))
        piston = float(np.sum(weight * phase) / np.sum(weight))
        rest = math.sqrt(float(np.sum(weight * (phase - piston) ** 2) / np.sum(weight)))
        rings = []
        for lo, hi in zip(RINGS_W, RINGS_W[1:], strict=False):
            ring = (r >= lo) & (r < hi)
            rings.append(float(np.sum(weight[ring] * phase[ring]) / np.sum(weight[ring])))
        row["vs_reference"] = {**against(run, base), "piston_rad": piston, "rest_rms_rad": rest, "rings_rad": rings}
    return rows


def drift_section(scene: Scene, det_n: int) -> dict[str, Any]:
    rows = drift_rows(scene, DRIFT_FIELDS, det_n)
    pistons = {row["field_n"]: abs(row["vs_reference"]["piston_rad"]) for row in rows}
    still = resolved(scene)
    small = {
        f"{w:g}": drift_rows(replace(still, source=replace(still.source, w_mm=w)), SMALL_BEAM_FIELDS, det_n)
        for w in SMALL_BEAMS_MM
    }
    return {
        "reference_field_n": DRIFT_REFERENCE,
        "rows": rows,
        "piston_exponent": math.log(pistons[2048] / pistons[1024]) / math.log(2.0),
        "small_beams": small,
    }


# --- 4-step ---------------------------------------------------------------------------------------------------------


def stepped(scene: Scene, step_mm: float) -> Scene:
    """M_B moved along its incoming beam (+y): OPL_b grows by that much, so ``M = U_a·U_b*`` gains ``+k·step``."""
    x, y, z = next(p for p in scene.parts if p.id == "M_B").position
    moved = (x, y + step_mm, z)
    return replace(scene, parts=tuple(replace(p, position=moved) if p.id == "M_B" else p for p in scene.parts))


def four_step_of(scene: Scene, config: JobConfig, step_mm: float) -> dict[str, float]:
    """V and phase from four real M_B moves against ``mutual`` at step 0: the area sums, as ``v_mutual`` takes them."""
    still = resolved(scene)
    sums = [float(np.sum(e2.Maps.of(run_scene(stepped(still, k * step_mm), config)).intensity)) for k in range(4)]
    maps = e2.Maps.of(run_scene(still, config))
    four = mt.four_step(*sums)
    v_m = v_of(maps)
    wrapped = np.angle(np.exp(1j * float(four.phase)) * np.conj(complex(np.sum(maps.mutual))))
    return {
        "step_um": step_mm * 1e3,
        "v_four_step": float(four.v),
        "v_mutual": v_m,
        "v_dev": abs(float(four.v) - v_m) / v_m,
        "phase_err_rad": abs(float(wrapped)),
    }


# --- L3 -------------------------------------------------------------------------------------------------------------


def excursion_of(scene: Scene, n_env: int, field_n: int, det_n: int) -> dict[str, Any]:
    """Plan line 284's test as the job runs it on a scene with a band: ``plan.lut_rule``, ``plan.l3_off``. The
    representations are taken at the band's edges, where the rule reads ``Δ_ab``."""
    config = JobConfig(
        field_n=field_n, det_n=det_n, surface_model="ray", n_env=n_env, levels=LUT_LEVELS, l3_rule=True, promote=False
    )
    plan = plan_job(scene, config)
    kinds = set()
    for sigma in (plan.band.sigma_lo, plan.band.sigma_hi):
        for arm in plan.arms:
            built = run_arm(with_wavelength(arm.path, 1.0 / sigma), plan.grid, "ray")
            kinds.add(f"{arm.index}:{built.field.representation}")
    return {
        "fwhm_um": scene.source.fwhm_um,
        "wl_um": scene.source.wl_um,
        "n_env_given": n_env,
        "n_nodes": int(plan.node_sigma.size),
        "n_sigma": plan.spectrum.n,
        "lut_rule": plan.lut_rule,
        "l3_off": plan.l3_off,
        "uses_lut": plan.uses_lut,
        "representations": sorted(kinds),
    }


def near_focus_scene(fwhm_um: float = 0.03) -> Scene:
    """F26's situation on this scene's parts: one LA1131, convex side toward the beam, D1 60 mm past that vertex, 530
    nm. There the field keeps a sphere reference and ``Δ_ab`` moves with λ: the control that the excursion is not stuck
    at 0."""
    scene = resolved(bs.s_l(convex_facing=False))
    parts = []
    for p in scene.parts:
        if p.id == "L1":
            parts.append(replace(p, position=(250.0, 240.0, 0.0), normal=(0.0, 1.0, 0.0)))
        elif p.id != "L2":
            parts.append(p)
    arms = tuple(replace(a, path=tuple(t for t in a.path if t != "L2:P")) for a in scene.arms)
    source = replace(scene.source, wl_um=bs.LED_UM, fwhm_um=fwhm_um)
    return replace(scene, parts=tuple(parts), arms=arms, source=source, targets={})


def l3_section(scene: Scene, final: JobConfig, ckpt: common.Checkpoint) -> dict[str, Any]:
    plan = plan_job(scene, final)
    field_n, det_n = final.field_n, final.det_n
    rows = []
    for fwhm in BANDS_UM:
        banded = replace(scene, source=replace(scene.source, fwhm_um=fwhm))
        for n_env in BAND_NODES:
            key = {"rev": REV, "kind": "l3", "fwhm": fwhm, "n_env": n_env, "field": field_n, "det": det_n}
            rows.append(cached(ckpt, key, lambda b=banded, m=n_env: excursion_of(b, m, field_n, det_n)))
            print(f"  L3 band: {rows[-1]}", flush=True)
    control = cached(
        ckpt,
        {"rev": REV, "kind": "l3_control", "field": 256, "det": 256},
        lambda: excursion_of(near_focus_scene(), 1, 256, 256),
    )
    print(f"  L3 control: {control}", flush=True)
    return {
        "scene": {
            "monochromatic": plan.band.monochromatic,
            "uses_lut": plan.uses_lut,
            "n_sigma": plan.spectrum.n,
            "n_nodes": int(plan.node_sigma.size),
            "levels": sorted(final.levels),
            "l3_rule": final.l3_rule,
            "lut_rule": plan.lut_rule,
        },
        "bands_on_this_geometry": rows,
        "control_near_focus": control,
    }


# --- controls -------------------------------------------------------------------------------------------------------


def moved_l2(scene: Scene, delta_mm: float) -> Scene:
    x, y, z = next(p for p in scene.parts if p.id == "L2").position
    moved = (x, y + delta_mm, z)
    return replace(scene, parts=tuple(replace(p, position=moved) if p.id == "L2" else p for p in scene.parts))


def controls_of(
    scene: Scene, base: JobConfig, final: JobConfig, walk: dict[str, Any], ckpt: common.Checkpoint
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Planted defects for each estimator of this result: ``negative_controls`` rows and the numbers behind them."""
    still = resolved(scene)
    target = scene.targets["v_ray"]
    memo: list[e2.Maps] = []

    def base_maps() -> e2.Maps:
        if not memo:
            memo.append(e2.Maps.of(run_scene(scene, base)))
        return memo[0]

    thin = cached(
        ckpt,
        {"rev": REV, "kind": "thin", "config": base.key()},
        lambda: _thin_row(scene, base, base_maps(), target),
    )
    gaps = []
    for delta in GAP_ERRORS_MM:

        def gap_row(d: float = delta) -> dict[str, Any]:
            v = v_of(e2.Maps.of(run_scene(moved_l2(still, d), final)))
            return {"delta_mm": d, "v_mutual": v, "v_dev": abs(v - target) / target}

        gaps.append(cached(ckpt, {"rev": REV, "kind": "gap", "delta": delta, "config": final.key()}, gap_row))

    def piston_row() -> dict[str, Any]:
        maps = e2.Maps.of(run_scene(scene, final))
        planted = e2.Maps(maps.ia, maps.ib, maps.mutual * np.exp(1j * math.pi / 4.0), maps.n)
        return {
            **{k: v for k, v in e2.change_from(planted, maps).items()},
            "v_dev": abs(v_of(planted) - v_of(maps)) / v_of(maps),
            "phase_of_sum_deg": math.degrees(float(np.angle(complex(np.sum(maps.mutual))))),
        }

    piston = cached(ckpt, {"rev": REV, "kind": "piston", "config": final.key()}, piston_row)

    def ratio_row() -> dict[str, Any]:
        unequal = replace(
            still, parts=tuple(replace(p, params={"R": 0.8}) if p.id == "BS1" else p for p in still.parts)
        )
        maps = e2.Maps.of(run_scene(unequal, final))
        return e2.change_from(maps, e2.Maps.of(run_scene(scene, final)))

    ratio = cached(ckpt, {"rev": REV, "kind": "ratio", "config": final.key()}, ratio_row)

    def model_negative() -> dict[str, Any]:
        maps = e2.Maps.of(run_scene(scene, final))
        return {
            "no_diffraction": model_row(maps, model_maps(still, maps.n, diffraction=False)),
            "no_focus_pi": model_row(maps, model_maps(still, maps.n, focus_pi=False)),
        }

    planted_model = cached(ckpt, {"rev": REV, "kind": "model_negative", "config": final.key()}, model_negative)

    step_mm = scene.source.wl_um * 1e-3 / 4.0
    bad_step = cached(
        ckpt,
        {"rev": REV, "kind": "four_step_bad", "config": final.key()},
        lambda: four_step_of(scene, final, step_mm / 2.0),
    )
    first_i_fail = next((r for r in walk["rows"] if not r.get("passes_quarter", False)), None)
    gap_caught = next((g for g in gaps if g["v_dev"] > V_TOL), None)
    rows = [
        {
            "name": "얇은 렌즈 모델, 기준점 대비 세기",
            "expected": f"|I| rel L2 > {e2.LIMIT_I:g}",
            "observed": f"{thin['i_rel_l2']:.2e} (V {thin['v_mutual']:.4f}, 광선 편차 {thin['v_dev']:.2%})",
            "ok": thin["i_rel_l2"] > e2.LIMIT_I,
        },
        {
            "name": "L2 축 방향 오차 (4f 깨짐), 광선 기준 V",
            "expected": "V 편차 > 2 %",
            "observed": ("; ".join(f"{g['delta_mm']:g} mm: V {g['v_mutual']:.4f} ({g['v_dev']:.2%})" for g in gaps)),
            "ok": gap_caught is not None,
        },
        {
            "name": "팔 위상 λ/8 (π/4) 심기, 세기와 V",
            "expected": f"세기 rel L2 > {e2.LIMIT_I:g}, V는 그대로 (V는 위상을 못 본다)",
            "observed": (
                f"세기 {piston['i_rel_l2']:.2e}, V 편차 {piston['v_dev']:.1e}, 픽셀 V 사용률 {piston['v_usage']:.1e}"
            ),
            "ok": piston["i_rel_l2"] > e2.LIMIT_I and piston["v_dev"] < 1e-9,
        },
        {
            "name": "BS1 R = 0.8, 픽셀 V 사용률",
            "expected": "사용률 > 1",
            "observed": f"사용률 {ratio['v_usage']:.1f}, 최대 오차 {ratio['v_max_err']:.3f}",
            "ok": ratio["v_usage"] > 1.0,
        },
        {
            "name": "격자 사다리가 실제로 탈락한다",
            "expected": "더 낮은 격자에서 ¼ 규칙 탈락",
            "observed": "탈락 없음" if first_i_fail is None else f"{first_i_fail['label']}: {_line(first_i_fail)}",
            "ok": first_i_fail is not None,
        },
        {
            "name": "독립 모델에서 초점 통과 π 뺌",
            "expected": f"세기 rel L2 > {e2.LIMIT_I:g}",
            "observed": f"{planted_model['no_focus_pi']['i_rel_l2']:.3f}",
            "ok": planted_model["no_focus_pi"]["i_rel_l2"] > e2.LIMIT_I,
        },
        {
            "name": "4-step 단계 λ/8 (원래 λ/4)",
            "expected": "4-step V가 mutual에서 2 % 넘게 벗어남",
            "observed": (
                f"V {bad_step['v_four_step']:.4f} vs mutual {bad_step['v_mutual']:.4f} ({bad_step['v_dev']:.1%})"
            ),
            "ok": bad_step["v_dev"] > V_TOL,
        },
    ]
    numbers = {
        "thin": thin,
        "gap": gaps,
        "piston": piston,
        "ratio": ratio,
        "model_planted": planted_model,
        "four_step_bad": bad_step,
    }
    return rows, numbers


def _thin_row(scene: Scene, base: JobConfig, base_maps: e2.Maps, target: float) -> dict[str, Any]:
    maps = e2.Maps.of(run_scene(scene, replace(base, surface_model="thin")))
    change = against(maps, base_maps)
    return {**change, "v_mutual": v_of(maps), "v_dev": abs(v_of(maps) - target) / target}


# --- the rest -------------------------------------------------------------------------------------------------------


def brute_identity(scene: Scene, final: JobConfig) -> dict[str, Any]:
    """What ``--brute`` really compares on this scene."""
    brute = replace(final, levels=e2.BRUTE_LEVELS, n_env=None, surface_model="ray")
    a, b = run_scene(scene, final), run_scene(scene, brute)
    ma, mb = e2.Maps.of(a), e2.Maps.of(b)
    return {
        "ia_bit_identical": bool(np.array_equal(ma.ia, mb.ia)),
        "ia_rel_l2": mt.rel_l2(ma.ia, mb.ia),
        "ib_rel_l2": mt.rel_l2(ma.ib, mb.ib),
        "n_replays_final": a.n_replays,
        "n_replays_brute": b.n_replays,
        "same_jobs_otherwise": a.n_sigma == b.n_sigma and a.m == b.m,
    }


def tilt_range(final: JobConfig, base: JobConfig, ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    rows = []
    for alpha in TILTS_MRAD:
        scene = bs.s_l(m_b_tilt_mrad=alpha)

        def one(s: Scene = scene, a: float = alpha) -> dict[str, Any]:
            maps_base = e2.Maps.of(run_scene(s, base))
            result = run_scene(s, final)
            change = against(e2.Maps.of(result), maps_base)
            plan = plan_job(s, final)
            return {
                "m_b_tilt_mrad": a,
                **change,
                "passes_quarter": e2.passes_quarter(change),
                "det_n": result.det.nx,
                "px_per_fringe": None if plan.nyquist is None else plan.nyquist.px_per_fringe,
                "defects": list(result.defects),
                "wall_s": result.seconds["total"],
            }

        rows.append(cached(ckpt, {"rev": REV, "kind": "tilt", "alpha": alpha, "final": final.key()}, one))
        print(f"  tilt {alpha}: {rows[-1]}", flush=True)
    return rows


def measure() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    detail = e2.load_detail(NAME)
    if not detail["cases"]:
        raise SystemExit("run the driver's --accuracy first (module docstring)")
    entry = detail["cases"][0]
    case = e2.scene_cases(NAME)[0]
    final = e2.config_from(entry["final"])
    base = e2.config_from(entry["base"])
    scene = case.scene
    ckpt = common.checkpoint(CKPT)
    with common.cpu_slots(1):
        out: dict[str, Any] = {"sign_test": sign_test()}
        out["rays"] = cached(ckpt, {"rev": REV, "kind": "rays"}, lambda: ray_section(scene))
        print(f"  rays: {out['rays']}", flush=True)
        out["grid_truth"] = [
            cached(ckpt, {"rev": REV, "kind": "truth", "field": n}, lambda n=n: grid_truth(scene, n, final.det_n))
            for n in TRUTH_FIELDS
        ]
        walk = ladder("convex", scene, base, final, ckpt)
        out["ladder"] = walk
        out["ladder_field"] = walk_summary(walk["rows"], "field_n")
        out["ladder_det"] = walk_summary(walk["rows"], "det_n")

        def model_of(config: JobConfig) -> dict[str, Any]:
            maps = e2.Maps.of(run_scene(scene, config))
            return model_row(maps, model_maps(resolved(scene), maps.n))

        out["model_final"] = cached(ckpt, {"rev": REV, "kind": "model", "config": final.key()}, lambda: model_of(final))
        out["model_base"] = cached(ckpt, {"rev": REV, "kind": "model", "config": base.key()}, lambda: model_of(base))
        print(f"  model final: {out['model_final']}", flush=True)
        print(f"  model base: {out['model_base']}", flush=True)
        step_mm = scene.source.wl_um * 1e-3 / 4.0
        out["four_step"] = cached(
            ckpt, {"rev": REV, "kind": "four_step", "config": final.key()}, lambda: four_step_of(scene, final, step_mm)
        )
        print(f"  four step: {out['four_step']}", flush=True)
        out["brute_identity"] = cached(
            ckpt, {"rev": REV, "kind": "brute_identity", "config": final.key()}, lambda: brute_identity(scene, final)
        )
        print(f"  brute: {out['brute_identity']}", flush=True)
        out["l3"] = l3_section(scene, final, ckpt)
        controls, numbers = controls_of(scene, base, final, walk, ckpt)
        out["controls"] = numbers
        for row in controls:
            print(f"  control: {row}", flush=True)
        out["tilt"] = tilt_range(final, base, ckpt)
        out["drift"] = cached(ckpt, {"rev": REV, "kind": "drift"}, lambda: drift_section(scene, final.det_n))
        flats = e2.Case(1, "convex_facing=0", bs.s_l(convex_facing=False))
        protocol = e2.protocol_case(NAME, flats, ckpt)
        final_flats = e2.config_from(protocol["final"])
        base_flats = e2.config_from(protocol["base"])

        def model_of_flats() -> dict[str, Any]:
            maps = e2.Maps.of(run_scene(flats.scene, final_flats))
            return model_row(maps, model_maps(resolved(flats.scene), maps.n))

        out["flats"] = {
            "protocol": protocol,
            "ladder": ladder("flats", flats.scene, base_flats, final_flats, ckpt),
            "model_final": cached(
                ckpt, {"rev": REV, "kind": "model_flats", "config": final_flats.key()}, model_of_flats
            ),
        }
    return out, controls


# --- result ---------------------------------------------------------------------------------------------------------


def notes_of(detail: dict[str, Any], checks: dict[str, Any]) -> list[str]:
    """``notes_ko``: every number from this run. What rests on the weak footing is said first."""
    entry = detail["cases"][0]
    row = entry["final_row"]
    score, change = row["score"], row["change"]
    model, brute, rays = checks["model_final"], checks["brute_identity"], checks["rays"]
    thin, piston = checks["controls"]["thin"], checks["controls"]["piston"]
    field, det = checks["ladder_field"], checks["ladder_det"]
    rows = {r["label"]: r for r in checks["ladder"]["rows"]}
    lowest = rows[f"field_n={FIELD_RUNGS[-1]}"]
    finest = checks["ladder"]["final_vs_finest"]
    l3 = checks["l3"]
    bands = l3["bands_on_this_geometry"]
    control = l3["control_near_focus"]
    kinds = sorted({k for b in bands for k in b["representations"]})
    decisions = sorted({b["lut_rule"]["decision"] for b in bands})
    det_text = "; ".join(
        f"{n}²: |I| {rows[f'det_n={n}']['change']['i_rel_l2']:.1e}, 픽셀 V 사용률 "
        f"{rows[f'det_n={n}']['change']['v_usage']:.1e}, 면적 V 사용률 {rows[f'det_n={n}']['change']['area_usage']:.1e}"
        for n in DET_RUNGS
    )
    det_control = "; ".join(
        f"{c['title']}: |I| {c['change']['i_rel_l2']:.1e}, 픽셀 V 사용률 {c['change']['v_usage']:.2f}, "
        f"탈락 = {c['failed']}"
        for c in entry["det_controls"]
    )
    drift = {row["field_n"]: row for row in checks["drift"]["rows"]}
    small = checks["drift"]["small_beams"]
    pistons = ", ".join(
        f"{n}²: {drift[n]['vs_reference']['piston_rad']:+.1e}" for n in DRIFT_FIELDS if n != DRIFT_REFERENCE
    )
    model_is = ", ".join(f"{n}²: {drift[n]['vs_model']['i_rel_l2']:.1e}" for n in DRIFT_FIELDS)
    air = max(abs(row["b_on_axis_err_rad"]) for row in checks["drift"]["rows"])
    small_is = ", ".join(
        f"w0 {w} mm: A팔 축상 위상 {min(r['a_on_axis_err_rad'] for r in rows_w):+.2e}~"
        f"{max(r['a_on_axis_err_rad'] for r in rows_w):+.2e} rad, "
        f"모델 대비 세기 {rows_w[-1]['vs_model']['i_rel_l2']:.1e}"
        for w, rows_w in small.items()
    )
    replays = sorted({r["n_replays"] for r in detail["direct"]})
    driver_thin = next(n for n in detail["negatives"] if "얇은 렌즈" in n["name"])
    flats = checks["flats"]["protocol"]
    flats_score = flats["final_row"]["score"]
    i_limit, i_quarter = e2.LIMIT_I, e2.QUARTER["i_rel_l2"]
    return [
        "시간은 lead drain 전까지 잠정(단일 스레드). B팔은 펼친 경로, A팔은 유리가 있어 surface_op.ray 그대로다. "
        "게이트 장면은 계획 757대로 볼록면 마주봄이고, 이는 설계 방향의 반대다.",
        "약한 근거 1, 세기와 픽셀 V: §6 기준은 렌즈 팔을 다루지 않는다. 세기 ≤ 5e-3과 픽셀 V는 같은 코드의 기준점"
        f"(필드 512², 검출 1024²)에 대한 자기 일치다. 최종 |I| {change['i_rel_l2']:.2e}, "
        f"픽셀 V 사용률 {change['v_usage']:.1e}. 필드 1024² 대비로도 |I| {finest['i_rel_l2']:.2e}.",
        "약한 근거 2, --brute: 레이저, 1 파장, 1 발광점이라 L0와 최종 조합이 같은 작업이다. "
        f"A팔 비트 동일 = {brute['ia_bit_identical']}, 차이는 B팔 펼침뿐이다(Ib rel L2 {brute['ib_rel_l2']:.2e}). "
        "렌즈 팔에 대해서는 아무것도 말하지 않는다.",
        f"약한 근거 3, V: 기준은 1이 아니라 광선 추정이다. 고정값 {rays['v_ray_pinned']}, 다시 잰 값 "
        f"{rays['v_ray_live']:.4f}, 회절 없음. 최종 V {score['v_mutual']:.5f}, 편차 {score['v_mutual_dev']:.2%}. "
        f"V ±2 %는 격자도 렌즈 모델도 가르지 못한다: 필드 {FIELD_RUNGS[-1]}²에서 V {lowest['v_mutual']:.4f} "
        f"(편차 {lowest['v_dev']:.2%}), 얇은 렌즈 모델 V {thin['v_mutual']:.4f} (편차 {thin['v_dev']:.2%}). "
        "격자를 정한 것은 V가 아니라 세기다.",
        "픽셀 V는 레이저에서 위상을 보지 않는다: |M|² = Ia·Ib이므로 V(P) = 2√(Ia·Ib)/(Ia + Ib), 세기 비만 본다. "
        f"팔 위상에 π/4를 심어도 사용률 {piston['v_usage']:.1e}. 위상을 보는 지표는 세기, 면적 V, 복소 mutual이다. "
        f"이 장면의 합 mutual 위상은 {piston['phase_of_sum_deg']:.1f}°라 세기가 위상에 민감하지만, 그것은 우연이다.",
        "더 단단한 근거(계획에 없는 교차 확인, optray 없음): 테스트 커널의 광선(OPL, 광선 따라 에너지) × "
        "그 광선 행렬의 "
        f"근축 Gaussian. 최종 격자에서 Ia {model['ia_rel_l2']:.2e}, Ib {model['ib_rel_l2']:.2e}, "
        f"전체 세기 {model['i_rel_l2']:.2e}, 복소 mutual {model['mutual_rel_l2']:.2e}, "
        f"V {model['v_model']:.5f} (작업 {model['v_job']:.5f}). "
        "광선 V와의 차이는 두 팔의 자유 공간 곡률 차이로 설명된다. "
        "이 모델은 근축 Gaussian과 광선의 곱이라 회절과 수차의 결합은 없다.",
        f"드라이버의 음성 대조 '{driver_thin['name']}'은 이 장면에서 잡히지 않는다(ok = {driver_thin['ok']}): "
        f"{driver_thin['observed']}. 같은 결함을 기준점 대비 세기는 잡는다({thin['i_rel_l2']:.2e} > {i_limit:g}). "
        "이 행이 남으면 공식 --timed의 합격 쓰기를 write_result가 거부한다: lead 결정 필요.",
        "검출 사다리는 드라이버의 detector_row로 판정한다: 작업 없이 기준 맵에서, 표본을 3차 B-스플라인으로 "
        "기준 격자에 "
        f"복원한다. {det_text}. 대조 {det_control}. ¼ 규칙 탈락 단 {det['first_quarter_fail'] or '없음'}"
        f"(시험 범위 {DET_RUNGS[-1]}²까지). 최종 {row['det_n']}²는 계획의 가장 낮은 단이지 이 장면의 한계가 아니다. "
        "M_B 기움이 있으면 무늬가 검출 격자를 정한다(params.scene_checks.tilt).",
        "기준점이 수렴점은 아니다. 필드를 512²보다 올리면 렌즈 팔의 위상이 움직인다(v1.1 결함 후보, 고치지 않고 보고). "
        f"512² 대비 합 위상 [rad] {pistons}, N의 {checks['drift']['piston_exponent']:.1f}제곱으로 자라고 반지름 방향 "
        f"잔물결이 있다. 공기 팔은 축상 위상 오차 {air:.0e} rad 이하로 움직이지 않는다. "
        f"독립 모델 대비 세기 {model_is}: 128²~512²는 좋고 2048²는 5e-3을 넘는다. 계획의 필드 범위(128~512) 밖이라 "
        "판정에 넣지 않았다. 렌즈 팔의 검출면 격자는 모든 N에서 간격이 "
        f"{min(r['a_dx_mm'] for r in drift.values()):.4f}~{max(r['a_dx_mm'] for r in drift.values()):.4f} mm로 "
        f"같고 창만 커지며(2048²에서 {drift[2048]['a_shape'][0]}점), fresnel_invalid(Debye 경로)가 뜬다. "
        f"같은 N에서 빔이 작으면 경로가 달라지고 N에 따라 움직이지 않는다({small_is}): 원인은 입력 간격이 아니다. "
        "작은 빔의 모델 차이는 작업의 N 수렴으로 보아 모델의 한계다(z/z_R이 크다).",
        f"여유: 최종 필드의 |I| 변화는 ¼ 문턱의 {change['i_rel_l2'] / i_quarter:.0%}, 한도의 "
        f"{change['i_rel_l2'] / i_limit:.0%}. 필드 사다리: ¼ 규칙은 {field['first_quarter_fail']}²에서, 한도는 "
        f"{field['first_full_fail']}²에서 처음 깨진다.",
        f"L3: 이 장면에서는 쓰지 않는다. 레이저라 N_σ = {l3['scene']['n_sigma']}, 노드 {l3['scene']['n_nodes']}개, "
        f"최종 levels {l3['scene']['levels']}, l3_rule = {l3['scene']['l3_rule']}, "
        f"lut_rule = {l3['scene']['lut_rule']}. "
        "F26 시험으로 꺼지는 것이 아니라 띠가 없어 켜질 일이 없다(RK20 해당 없음). "
        f"같은 기하에 가상의 띠(FWHM {min(BANDS_UM) * 1e3:g}~{max(BANDS_UM) * 1e3:g} nm)를 주면 작업의 규칙은 "
        f"excursion 최대 {max(b['lut_rule']['excursion_given_rad'] for b in bands):.1e} rad, 판정 {decisions}, "
        f"L3 꺼짐 = {sorted({b['l3_off'] for b in bands})}, 표현 {kinds}: 검출면이 양 팔 모두 plane 표현이라 Δ_ab가 "
        "σ를 타지 않는다. 규칙 자체는 F26 조건의 대조"
        "(볼록면 입사 LA1131 한 장, 꼭짓점 뒤 60 mm, 530 nm, FWHM 30 nm)에서 "
        f"노드 1개일 때 {control['lut_rule']['excursion_given_rad']:.2f} rad, 판정 {control['lut_rule']['decision']}, "
        f"노드 {control['lut_rule']['n_env']}개, 표현 {control['representations']}.",
        "--direct의 225×3×2, 45×21×2 표지는 이 장면에서 뜻이 없다: "
        "레이저라 M과 N_σ가 무시되어 실제로는 1 × 1 × 2 팔이고, "
        f"n_replays = {replays}. --scans는 이 장면에 항목이 없다.",
        f"k·α_max·dx 규칙은 레이저에서 공허하다(field_tilt_rad = {row['field_tilt_rad']:g}). "
        "반정수 u와 창 걸침 시험은 발광점도 띠도 없어 해당 없다.",
        f"평면 마주봄(설계 방향, 게이트 아님): 최종 필드 {flats['final']['field_n']}², "
        f"검출 {flats['final_row']['det_n']}², V {flats_score['v_mutual']:.5f}, 광선 기준 {flats_score['v_ray']} "
        f"(편차 {flats_score['v_mutual_dev']:.2%}), 기준점 대비 |I| {flats['final_row']['change']['i_rel_l2']:.2e}.",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fresh", action="store_true", help="empty this script's checkpoint first")
    args = parser.parse_args(argv)
    if args.fresh:
        common.checkpoint(CKPT).clear()
    checks, controls = measure()
    detail = e2.load_detail(NAME)
    entry = detail["cases"][0]
    prior = common.read_result(EXP) or {}
    criteria = e2.criteria_of(detail)
    row = entry["final_row"]
    criteria.append(
        common.Criterion(
            "최종 vs 기준점 픽셀 V 사용률", row["change"]["v_usage"], 1.0, "<=", case=entry["label"], note="자기 일치"
        )
    )
    criteria.append(common.Criterion("4-step V vs mutual", checks["four_step"]["v_dev"], V_TOL, "<=", case="최종 격자"))
    model = checks["model_final"]
    note = "계획에 없는 교차 확인: §6 기준의 한도를 렌즈 팔의 독립 모델에 적용"
    criteria.append(
        common.Criterion(
            "독립 모델 대비 전체 세기 rel L2", model["i_rel_l2"], e2.LIMIT_I, "<=", case="최종 격자", note=note
        )
    )
    criteria.append(
        common.Criterion("독립 모델 대비 V 편차", model["v_dev_model"], V_TOL, "<=", case="최종 격자", note=note)
    )
    common.write_detail(f"{EXP}.checks", checks)
    final = entry["final"]
    summary = (
        f"S-L: 최소 필드 {final['field_n']}², 검출 {row['det_n']}², N_σ = {row['n_sigma']}, "
        f"M = {row['m'][0]} × {row['m'][1]}, V 편차 {row['score']['v_mutual_dev']:.2%}, 잠정 {row['wall_s']:.1f} s. "
        "L3 안 씀(레이저). 세기는 자기 일치와 교차 확인뿐"
    )
    common.write_result(
        EXP,
        "미완료",
        summary,
        criteria,
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=list({c["name"]: c for c in (*prior.get("negative_controls", ()), *controls)}.values()),
        checked_range={
            **prior.get("checked_range", {}),
            "field_n": sorted({*FIELD_RUNGS, *DRIFT_FIELDS}),
            "w0_mm": [1.0, *SMALL_BEAMS_MM],
            "det_n": sorted({*DET_RUNGS, 1024}),
            "orientation": ["볼록면 마주봄 (계획, 게이트)", "평면 마주봄 (설계 방향, 게이트 아님)"],
            "m_b_tilt_mrad": [0.0, *TILTS_MRAD],
            "not_checked": "M² ≠ 1, 렌즈 편심(E1e 범위), D2, Fresnel. 위상 지도는 E1e 소관.",
        },
        timing=prior.get("timing"),
        params={
            **prior.get("params", {}),
            "scene_checks": {
                "ladder_field": checks["ladder_field"],
                "ladder_det": checks["ladder_det"],
                "final_vs_base": checks["ladder"]["final_vs_base"],
                "final_vs_finest": checks["ladder"]["final_vs_finest"],
                "above_base": checks["ladder"]["above_base"],
                "model_final": checks["model_final"],
                "model_base": checks["model_base"],
                "four_step": checks["four_step"],
                "brute_identity": checks["brute_identity"],
                "rays": checks["rays"],
                "sign_test": checks["sign_test"],
                "l3": checks["l3"],
                "tilt": checks["tilt"],
                "drift": {
                    "piston_exponent": checks["drift"]["piston_exponent"],
                    "rows": checks["drift"]["rows"],
                },
                "flats_final": checks["flats"]["protocol"].get("final"),
                "flats_final_row": checks["flats"]["protocol"].get("final_row"),
                "flats_model_final": checks["flats"]["model_final"],
                "flats_final_vs_finest": checks["flats"]["ladder"]["final_vs_finest"],
                "grid_truth": checks["grid_truth"],
            },
        },
        notes_ko=notes_of(detail, checks),
    )
    print(f"wrote {common.result_path(EXP)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
