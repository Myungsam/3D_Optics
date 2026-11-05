"""p0-v-finals: S-S's final combinations (job under test) against the independent dense reference (plan E2, §6.4).

Runs ``proto.fringe_job.run_scene`` as the thing tested, at the combination in ``results/E2.S-S.detail.json``, on the
listed frames and on frames between them, then reads it through ``p0-v-finals_ref.py`` (no proto import there):

  * pixel V on every pixel of the detector, at the plan's 10 % gate and below it (``e2_samples.score`` reads a 64-square
    subset);
  * area V, intensity with no free scale (the job's absolute level is known: c_a c_b* = 1/4) and with the lane's fitted
    scale, the complex mutual term, its phase;
  * the same job against the reference's midpoint sum at the job's own M, which leaves the job's fields alone.

Run ``uv run python scripts/bench_p0/verify/p0-v-finals_ss.py`` with one or more of these, each checkpointed under this
worktree's ``p0-v-finals.ss``:

    --listed       the nine listed frames, final combination
    --between      near frames between them, λ offsets
    --far-between  far frames between them, λ offsets
    --l5           L5, J × 1 and J × −1, frames that see the sign
    --plant        planted defects the estimators must catch
    --d2           the scene's other port, on the same frames
    --controls     the lane's negative controls, this estimator
    --ray          the a2 path against this reference, near frames
    --emitter      one emitter: replay and L5 against the reference
    --field-floor  near field grids past the ladder and the tilt rule
    --report       prints every stored row
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent))
import common  # noqa: E402

_spec = importlib.util.spec_from_file_location("finals_ref", _here / "p0-v-finals_ref.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["finals_ref"] = ref
_spec.loader.exec_module(ref)

import e2_samples as e2  # noqa: E402  the driver: only to read the final combination and the lane's score
from proto import fringe_job as fj  # noqa: E402  the thing under test
from proto.fringe_job import JobConfig, plan_job, run_scene  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

EXP = "p0-v-finals.ss"
REV = "ss-2"
LAM = 0.53  # µm
GATES = (0.1, 0.05, 0.01, 1e-3)
BRUTE = frozenset({"L2", "L4"})
GRID_NEAR = {"field_n": 128, "det_n": 256}
GRID_FAR = {"field_n": 512, "det_n": 256}


def final_of(label: str) -> JobConfig:
    detail = e2.load_detail("S-S")
    entry = next(c for c in detail["cases"] if c["label"] == label)
    return e2.config_from(entry["final"])


def near_config() -> JobConfig:
    return JobConfig(levels=BRUTE, surface_model="straight", **GRID_NEAR)


def far_config() -> JobConfig:
    return JobConfig(levels=BRUTE, surface_model="straight", **GRID_FAR)


def compare(result, a: float, d_mm: float, half: float, beam: ref.Beam, port_sign: float = 1.0) -> dict:
    """Everything this verifier reads of one finished job. ``port_sign`` is −1 at D2, where c_a c_b* = (1/2)(−1/2)."""
    n = result.det.nx
    ia_job, ib_job = result.arm_intensity[0], result.arm_intensity[1]
    m_job = result.mutual[(0, 1)]
    dx = 2.0 * half / n
    if abs(result.det.dx - dx) > 1e-12:
        raise ValueError("the job's detector is not this frame's")
    c = (np.arange(n) - n // 2) * dx
    # Detector columns are global +y (bench_scenes: u_axis Y), rows −z; the emitter is symmetric in z.
    rows, cols = np.meshgrid(c, c, indexing="ij")
    fr = ref.Frame(a, a, d_mm)
    s = a * abs(1.0 - fr.s_a / ref.F_MM)
    keep = np.hypot(np.abs(cols - d_mm / 2.0) - d_mm / 2.0, np.abs(rows)) <= 0.5 * s + 2.6 * 2.0
    eta, zeta = cols[keep], rows[keep]
    jd, iad, ibd = ref.cross_terms(fr, eta, zeta, beam)
    jm, iam, ibm = ref.cross_terms(
        fr, eta, zeta, beam, nodes=(ref.midpoint_nodes(a, result.m[0]), ref.midpoint_nodes(a, result.m[1]))
    )
    quarter = 0.25  # c_a c_b* of the two arms: (i/2)(−i/2); the job's arm intensity is c² Σ w |U|²

    def full(values: np.ndarray, dtype) -> np.ndarray:
        out = np.zeros(cols.shape, dtype)
        out[keep] = values
        return out

    j_ref, ia_ref, ib_ref = (
        port_sign * quarter * full(jd, np.complex128),
        quarter * full(iad, np.float64),
        quarter * full(ibd, np.float64),
    )
    j_mid = port_sign * quarter * full(jm, np.complex128)
    i_ref = ia_ref + ib_ref + 2.0 * j_ref.real
    i_job = ia_job + ib_job + 2.0 * m_job.real
    i_mid = quarter * full(iam, np.float64) + quarter * full(ibm, np.float64) + 2.0 * j_mid.real
    total_job_map = ia_job + ib_job
    v_job = 2.0 * np.abs(m_job) / np.where(total_job_map > 0, total_job_map, np.inf)
    v_ref = 2.0 * np.abs(j_ref) / np.where(ia_ref + ib_ref > 0, ia_ref + ib_ref, np.inf)
    total_mid = quarter * full(iam + ibm, np.float64)
    v_mid = 2.0 * np.abs(j_mid) / np.where(total_mid > 0, total_mid, np.inf)
    tol = 0.02 * np.maximum(v_ref, 0.2)
    out = {
        "a": a,
        "d_um": d_mm * 1e3,
        "u": a * d_mm / (LAM * 1e-3 * ref.F_MM),
        "m": list(result.m),
        "n_replays": result.n_replays,
        "wall_s": result.seconds["total"],
        "warnings": result.warnings,
        "defects": list(result.defects),
        "field_dx_mm": result.field_dx_mm,
        "field_tilt_rad": result.field_tilt_rad,
    }
    for frac in GATES:
        gate = i_ref >= frac * i_ref.max()
        usage = np.where(gate, np.abs(v_job - v_ref) / tol, 0.0)
        out[f"v_usage_{frac:g}"] = float(usage.max())
        out[f"v_err_{frac:g}"] = float(np.abs(v_job - v_ref)[gate].max())
        out[f"v_ref_max_{frac:g}"] = float(v_ref[gate].max())
        out[f"npix_{frac:g}"] = int(gate.sum())
        usage_mid = np.where(gate, np.abs(v_job - v_mid) / tol, 0.0)
        out[f"v_usage_vs_mid_{frac:g}"] = float(usage_mid.max())
    # the lane's own subset of this same map, for the comparison with its number
    stride = n // 64
    gate64 = i_ref[::stride, ::stride] >= 0.1 * i_ref[::stride, ::stride].max()
    out["v_usage_64"] = float(np.where(gate64, (np.abs(v_job - v_ref) / tol)[::stride, ::stride], 0.0).max())
    # intensity: no scale, and with a fitted one as ``e2_samples.score``
    fit = float(np.sum(i_job * i_ref) / np.sum(i_ref * i_ref))
    out["i_rel_noscale"] = float(np.linalg.norm(i_job - i_ref) / np.linalg.norm(i_ref))
    out["i_rel_fit"] = float(np.linalg.norm(i_job / fit - i_ref) / np.linalg.norm(i_ref))
    out["i_scale_fit"] = fit
    out["i_rel_vs_mid"] = float(np.linalg.norm(i_job - i_mid) / np.linalg.norm(i_mid))
    out["i_peak_abs_err_over_bright"] = float(np.abs(i_job - i_ref).max() / (ia_ref + ib_ref).max())
    out["i_frame_over_bright"] = float(i_ref.max() / (ia_ref + ib_ref).max())
    # arms
    out["ia_rel"] = float(np.linalg.norm(ia_job - ia_ref) / np.linalg.norm(ia_ref))
    out["ib_rel"] = float(np.linalg.norm(ib_job - ib_ref) / np.linalg.norm(ib_ref))
    # the mutual term, complex: the sign of its imaginary part is what J's sign changes
    out["mutual_rel"] = float(np.linalg.norm(m_job - j_ref) / np.linalg.norm(j_ref))
    out["mutual_rel_vs_mid"] = float(np.linalg.norm(m_job - j_mid) / np.linalg.norm(j_mid))
    out["mutual_rel_conj"] = float(np.linalg.norm(m_job - np.conj(j_ref)) / np.linalg.norm(j_ref))
    # area
    total_job = float(np.sum(ia_job + ib_job))
    overlap = math.exp(-(d_mm * d_mm) / (2.0 * 2.0 * 2.0))
    out["v_area_job"] = 2.0 * abs(complex(np.sum(m_job))) / total_job / overlap
    out["v_area_ref"] = ref.v_area(jd, iad, ibd, d_mm)
    out["v_area_usage"] = abs(out["v_area_job"] - out["v_area_ref"]) / (0.02 * max(out["v_area_ref"], 0.2))
    out["shear_cols_mm"] = float(np.sum(ia_job * cols) / np.sum(ia_job) - np.sum(ib_job * cols) / np.sum(ib_job))
    return out


def line(tag: str, r: dict) -> str:
    return (
        f"{tag:28s} u={r['u']:7.3f} M={r['m'][0]:3d}x{r['m'][1]:<2d} "
        f"V@10%={r['v_usage_0.1']:.3f} (64²:{r['v_usage_64']:.3f}, field-only {r['v_usage_vs_mid_0.1']:.3f}) "
        f"@5%={r['v_usage_0.05']:.3f} @1%={r['v_usage_0.01']:.3f} @.1%={r['v_usage_0.001']:.3f} "
        f"area={r['v_area_job']:.5f}/{r['v_area_ref']:.5f} use {r['v_area_usage']:.3f} "
        f"I={r['i_rel_noscale']:.2e} fit={r['i_rel_fit']:.2e} vs-mid={r['i_rel_vs_mid']:.2e} "
        f"J={r['mutual_rel']:.2e} J-mid={r['mutual_rel_vs_mid']:.2e} conj={r['mutual_rel_conj']:.2e} "
        f"frame/bright={r['i_frame_over_bright']:.3f} shear={r['shear_cols_mm']:.4f} wall={r['wall_s']:.0f}"
    )


def run_frame(ckpt, beam, tag: str, scene_key: dict, config: JobConfig, *, extra: dict | None = None) -> dict:
    """One frame, checkpointed. ``scene_key`` is ``{"d_um": d, "far": bool}``."""
    key = {"rev": REV, "tag": tag, "scene": scene_key, "config": config.key(), **(extra or {})}
    found = ckpt.get(key)
    if found is not None:
        print(line(tag, found), flush=True)
        return found
    scene = bs.s_s(scene_key["d_um"], far=scene_key["far"])
    result = run_scene(scene, config)
    half = 9.5 if scene_key["far"] else 8.0
    a = 1.0 if scene_key["far"] else 0.2
    row = compare(result, a, scene_key["d_um"] * 1e-3, half, beam)
    row["lane_score"] = e2.score(result, scene, e2.reference_maps(scene))
    print(line(tag, row), flush=True)
    return ckpt.put(key, row)


def listed(ckpt, beam) -> None:
    for case in e2.scene_cases("S-S"):
        config = final_of(case.label)
        run_frame(
            ckpt, beam, case.label, {"d_um": case.scene.scan["d_um"], "far": bool(case.scene.scan["far"])}, config
        )


NEAR_FRAMES = [
    # u, λ offset in wavelengths
    (0.02, 0.5),
    (0.1, 0.0),
    (0.1, 0.25),
    (0.1, 0.5),
    (0.19, 0.5),
    (0.25, 0.5),
    (0.5, 0.25),
    (0.5, 0.5),
    (0.75, 0.0),
    (1.0, 0.0),
    (1.0, 0.25),
    (1.5, 0.25),
    (1.5, 0.5),
    (2.0, 0.25),
    (3.5, 0.0),
    (5.5, 0.25),
    (5.5, 0.5),
]
FAR_FRAMES = [
    (3.5, 0.0),
    (4.5, 0.0),
    (5.5, 0.25),
    (10.5, 0.5),
    (20.5, 0.25),
]


def between(ckpt, beam) -> None:
    config = near_config()
    for u, offset in NEAR_FRAMES:
        d_um = bs.d_for_u_um(u, 0.2) + offset * LAM
        run_frame(ckpt, beam, f"near u={u:g} +{offset:g}λ", {"d_um": d_um, "far": False}, config)


def far_between(ckpt, beam) -> None:
    config = far_config()
    for u, offset in FAR_FRAMES:
        d_um = bs.d_for_u_um(u, 1.0) + offset * LAM
        run_frame(ckpt, beam, f"far u={u:g} +{offset:g}λ", {"d_um": d_um, "far": True}, config)


def l5(ckpt, beam) -> None:
    """L5 against the dense reference, at a quarter wave and a half wave off the listed frames, right J and J × −1."""
    with_l5 = replace(far_config(), levels=BRUTE | {"L5"})
    frames = [(41.5, 0.25), (41.5, 0.5), (30.5, 0.25), (10.5, 0.25), (5.5, 0.25), (2.5, 0.25), (2.5, 0.0), (1.0, 0.25)]
    for u, offset in frames:
        d_um = bs.d_for_u_um(u, 1.0) + offset * LAM
        scene = {"d_um": d_um, "far": True}
        run_frame(ckpt, beam, f"L5 far u={u:g} +{offset:g}λ", scene, with_l5)
        run_frame(ckpt, beam, f"L5 J×−1 u={u:g} +{offset:g}λ", scene, replace(with_l5, l5_j_scale=-1.0))
    near = replace(near_config(), levels=BRUTE | {"L5"})
    for u, offset in [(5.5, 0.25), (1.5, 0.25)]:
        d_um = bs.d_for_u_um(u, 0.2) + offset * LAM
        run_frame(ckpt, beam, f"L5 near u={u:g} +{offset:g}λ", {"d_um": d_um, "far": False}, near)
        run_frame(ckpt, beam, f"L5 J×−1 near u={u:g} +{offset:g}λ", {"d_um": d_um, "far": False},
                  replace(near, l5_j_scale=-1.0))  # fmt: skip


def plant(ckpt, beam) -> None:
    """Defects the estimators here must catch, on the job's own code paths."""
    near = bs.d_for_u_um(1.5, 0.2) + 0.25 * LAM
    run_frame(ckpt, beam, "plant near M=3x3", {"d_um": near, "far": False}, replace(near_config(), m=(3, 3)))
    run_frame(
        ckpt,
        beam,
        "plant near no_beam_shift",
        {"d_um": near, "far": False},
        replace(near_config(), defect="no_beam_shift"),
    )
    far = bs.d_for_u_um(2.5, 1.0) + 0.25 * LAM
    run_frame(ckpt, beam, "plant far M=9x5", {"d_um": far, "far": True}, replace(far_config(), m=(9, 5)))
    run_frame(
        ckpt, beam, "plant far no_beam_shift", {"d_um": far, "far": True}, replace(far_config(), defect="no_beam_shift")
    )
    # the wrong scene against this reference: 1 µm of shear
    row = ckpt.get({"rev": REV, "tag": "plant frame off by 1 um"})
    if row is None:
        result = run_scene(bs.s_s(near + 1.0), near_config())
        row = ckpt.put({"rev": REV, "tag": "plant frame off by 1 um"}, compare_wrong_frame(result, near, beam))
    print("plant frame off by 1 um:", json.dumps({k: row[k] for k in ("i_rel_noscale", "mutual_rel")}), flush=True)


def compare_wrong_frame(result, d_um: float, beam) -> dict:
    return compare(result, 0.2, d_um * 1e-3, 8.0, beam)


def second_port(ckpt, beam) -> None:
    """D2 of the same scene, the port a listed integer-λ frame darkens: no offset, no other frame, the other output."""
    config = near_config()
    for u in (0.02, 0.1, 0.19, 0.25, 0.5, 1.5):
        d_um = bs.d_for_u_um(u, 0.2)
        key = {"rev": REV, "tag": "D2", "d_um": d_um, "config": config.key()}
        row = ckpt.get(key)
        if row is None:
            scene = bs.s_s(d_um)
            scene = replace(scene, detectors=tuple(reversed(scene.detectors)))
            result = run_scene(scene, config)
            row = ckpt.put(key, compare(result, 0.2, d_um * 1e-3, 8.0, beam, port_sign=-1.0))
        print(line(f"D2 near u={u:g}", row), flush=True)


def lane_controls(ckpt, beam) -> None:
    """The lane's own negative controls through this reference: the same scene and config, another estimator."""
    far = bs.d_for_u_um(5.5, 1.0)
    grid = {"field_n": 512, "det_n": 256, "surface_model": "straight"}
    run_frame(ckpt, beam, "lane M=3", {"d_um": far, "far": True}, JobConfig(m=(3, 3), **grid))
    run_frame(
        ckpt,
        beam,
        "lane no_beam_shift",
        {"d_um": far, "far": True},
        JobConfig(m=(43, 15), defect="no_beam_shift", **grid),
    )
    key = {"rev": REV, "tag": "lane u=M"}
    row = ckpt.get(key)
    if row is None:
        d_um = bs.d_for_u_um(5.0, 0.2)
        result = run_scene(bs.s_s(d_um), JobConfig(field_n=128, det_n=128, m=(5, 3), surface_model="straight"))
        total = float(np.sum(result.arm_intensity[0] + result.arm_intensity[1]))
        v = 2.0 * abs(complex(np.sum(result.mutual[(0, 1)]))) / total
        row = ckpt.put(key, {"v_mutual": v, "overlap": math.exp(-((d_um * 1e-3) ** 2) / 8.0)})
    print("lane u=M:", row, flush=True)


def ray_near(ckpt, beam) -> None:
    """The a2 path against the same reference, near frames: closes --brute without the job's L0, counts its warnings."""
    for u in (0.0, 0.5, 1.5, 5.5):
        d_um = bs.d_for_u_um(u, 0.2)
        row = run_frame(
            ckpt, beam, f"ray near u={u:g}", {"d_um": d_um, "far": False}, replace(near_config(), surface_model="ray")
        )
        print("  warnings", row["warnings"], flush=True)


def field_floor(ckpt, beam) -> None:
    """Near ``field_n`` past the ladder's last rung, through the job's own ``allow_tilt_violation``: at which grid does
    the row the lane reads 6.7e-7 on begin to fail? ``field_grid`` narrows its window below n ≈ 116, the rule stops at
    79."""
    d_um = bs.d_for_u_um(1.5, 0.2) + 0.25 * LAM
    for n in (112, 96, 64, 48, 40, 32):
        config = replace(near_config(), field_n=n, allow_tilt_violation=True)
        row = run_frame(ckpt, beam, f"near field {n}", {"d_um": d_um, "far": False}, config)
        print(f"  field {n}: tilt {row['field_tilt_rad']:.3f} rad, defects {row['defects']}", flush=True)


def one_emitter(beam) -> None:
    """One emitter on the detector: the job's replay and its L5 envelope against the reference's own field, each arm,
    far u = 41.5. The lane's 2.4e-5 is L5 against the replay; this holds both against a field neither of them made."""
    scene = bs.s_s(bs.d_for_u_um(41.5, 1.0), far=True)
    plan = plan_job(scene, replace(far_config(), levels=BRUTE | {"L5"}))
    envelopes = fj._l5_envelopes(plan, plan.centre_arms)
    fr = ref.Frame(1.0, 1.0, scene.scan["d_um"] * 1e-3)
    dx = plan.det.dx
    c = (np.arange(plan.det.nx) - plan.det.nx // 2) * dx
    rows, cols = np.meshgrid(c, c, indexing="ij")
    k = 2.0 * math.pi / (LAM * 1e-3)
    f = ref.F_MM
    for xy in ((0.5, 0.5), (0.5, -0.5), (-0.5, 0.25), (0.25, 0.0)):
        for i, (arm, b) in enumerate(zip(plan.arms, plan.centre_arms, strict=True)):
            s = fr.s_a if i == 0 else fr.s_b
            shift_c = fr.d if i == 0 else 0.0  # the arm's axis on the detector, columns
            fin = arm.fields.field(LAM, xy)
            replayed = fj.cmp.evaluate_arm(
                fj.cmp.Arm(b.replay(fin), b.opl_mm, arm.coeff), plan.det, order=3, cache=None
            )
            amp = np.asarray(replayed.amp, np.complex128)
            # the emitter's x is global y (detector columns), its y is global z = −rows
            ye, ze = xy
            dxh = math.sqrt(1.0 - (ye * ye + ze * ze) / f**2)
            cy, cz = ye * (1.0 - s / (f * dxh)) + shift_c, ze * (1.0 - s / (f * dxh))
            r = np.hypot(cols - cy, -rows - cz)
            table = beam.beam(LAM, s)
            tilt = np.exp(-1j * k * (-(ye / f) * (cols - shift_c) + (-(ze / f)) * (-rows)))
            analytic = beam.lookup(table, r) * tilt
            lit = np.abs(analytic) ** 2 >= 1e-3 * float(np.max(np.abs(analytic) ** 2))
            # one complex constant is the emitter's own and the reference plane's
            const = np.vdot(analytic[lit], amp[lit]) / np.vdot(analytic[lit], analytic[lit])
            rel_replay = float(np.linalg.norm(amp[lit] - const * analytic[lit]) / np.linalg.norm(amp[lit]))
            envelope, _ = envelopes[i]
            shift = arm.l5.j @ np.asarray(xy)
            tilt_um = fj.accel.tilt_values(_l5_tilt(arm, b, xy), *arm.tau_basis)
            mine = np.asarray(envelope.at(float(shift[0]), float(shift[1])), np.complex128) * np.exp(
                -2j * np.pi * tilt_um / LAM
            )
            const_l5 = np.vdot(analytic[lit], mine[lit]) / np.vdot(analytic[lit], analytic[lit])
            rel_l5 = float(np.linalg.norm(mine[lit] - const_l5 * analytic[lit]) / np.linalg.norm(mine[lit]))
            rel_l5_replay = float(np.linalg.norm(mine[lit] - amp[lit]) / np.linalg.norm(amp[lit]))
            print(
                f"emitter {xy} arm {i}: replay vs reference {rel_replay:.2e}, L5 vs reference {rel_l5:.2e}, "
                f"L5 vs replay {rel_l5_replay:.2e}, |const| {abs(const):.6f}",
                flush=True,
            )


def _l5_tilt(arm, built, xy) -> np.ndarray:
    """``l5_validity``'s plane wave of this emitter: the beam ray's hit, slopes and OPL."""
    hit, slopes, opl = arm.rays.beam(np.array([xy]))
    n = built.field.n
    return np.array(
        [
            1e3 * (opl[0] - arm.rays.opl_mm - n * float(slopes[0] @ hit[0])),
            1e3 * n * slopes[0, 0],
            1e3 * n * slopes[0, 1],
        ]
    )


def report(ckpt) -> None:
    for entry in ckpt._entries.values():
        value = entry["value"]
        if isinstance(value, dict) and "v_usage_0.1" in value:
            print(json.dumps(value, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in (
        "listed",
        "between",
        "far-between",
        "l5",
        "plant",
        "report",
        "d2",
        "controls",
        "ray",
        "emitter",
        "field-floor",
    ):
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    ckpt = common.checkpoint(EXP)
    if args.report:
        report(ckpt)
        return
    beam = ref.Beam()
    with common.cpu_slots(1):
        if args.field_floor:
            field_floor(ckpt, beam)
        if args.emitter:
            one_emitter(beam)
        if args.d2:
            second_port(ckpt, beam)
        if args.ray:
            ray_near(ckpt, beam)
        if args.controls:
            lane_controls(ckpt, beam)
        if args.between:
            between(ckpt, beam)
        if args.listed:
            listed(ckpt, beam)
        if args.plant:
            plant(ckpt, beam)
        if args.far_between:
            far_between(ckpt, beam)
        if args.l5:
            l5(ckpt, beam)


if __name__ == "__main__":
    main()
