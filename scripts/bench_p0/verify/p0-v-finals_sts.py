"""p0-v-finals: S-TS's final combinations (job under test) against the independent dense reference (plan E2, §6.4b).

``proto.fringe_job.run_scene`` is the thing tested. The reference (``p0-v-finals_ref.py``, no proto import) sums
emitters and wavelengths densely on the job's detector pixels, with the plan's trombone composed mirror by mirror. Each
row also holds the job against the reference's own midpoint and trapezoid sum at the job's M and N_σ, so what is left
is the job's fields, L1′, L3 and the envelope nodes, not the sampling rule.

Run ``uv run python scripts/bench_p0/verify/p0-v-finals_sts.py`` with one or more of these:

    --frames     listed and off-grid frames; ``--config '{"field_n": 256, "n_env": 3}'`` for another setting
    --dark       L0 on the dark frames, against L1′ + L3
    --lut        the dark frames with a finer LUT, without L3
    --levels     L1′, L3, nodes at every gate, vs L0
    --fourstep   the job's 4-step row on other frames
    --window     the window frames and N = 21, the job's V where the truth is 0
    --l5         L5 with a spectrum
    --brute      L0 on surface_op.ray against the final
    --signature  the §6.4b signature and geometry
    --rule       M and N_σ from the plan's text, no job
    --ladder     δσ and M rows, from the reference's fields
    --plant      defects the estimators must catch

Without ``--config`` the job takes each case's final from ``results/E2.S-TS.detail.json``, off-grid frames the final of
the nearest listed frame, which must exist.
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

import e2_samples as e2  # noqa: E402  the driver: the final combination, its 4-step row
from proto.accel import LevelNotAvailable  # noqa: E402
from proto.fringe_job import JobConfig, run_scene  # noqa: E402  the thing under test
from proto.scene_path import resolved  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

EXP = "p0-v-finals.sts"
REV = "sts-1"
LAM = 0.53
GATES = (0.1, 0.07, 0.05, 0.01, 1e-3)
BRUTE = frozenset({"L2", "L4"})
EXTENT = frozenset({"L1", "L1p", "L2", "L3", "L4"})

LISTED = [(0.0, 0.0), (133.0, 4.0), (1391.0, 0.0), (400.0, 4.0), (663.0, 2.0)]
DARK = [  # odd half waves at small OPD and shear: the port is dark, the frame's I is small against the arms'
    (0.0, LAM / 2.0),
    (0.0, 3.0 * LAM / 2.0),
    (0.0, 5.0 * LAM / 2.0),
    (26.5, LAM / 2.0),
    (66.0, LAM / 2.0),
    (133.0, LAM / 2.0),
]
OFF_GRID = [
    (0.0, 2.0),
    (0.0, 4.0),
    (0.0, 6.0),
    (0.0, 8.0),
    (66.0, 2.0),
    (133.0, 4.0 + LAM / 8.0),  # a quarter wave of arm phase: the 4-step's own phase
    (133.0, 4.0 + LAM / 4.0),
    (133.0, 8.0),
    (133.0, 16.0),
    (265.0, 0.0),
    (265.0, 4.0),
    (400.0, 8.0),
    (663.0, 2.0 + LAM / 4.0),
    (1391.0, LAM / 4.0),
    (1391.0, 2.0),
    (1391.0, 8.0),
    (3000.0, 0.0),
    (3000.0, 4.0),
    (133.0, -4.0),  # negative OPD, outside the lane's range
    (400.0, -4.0),
    *DARK,
]


def trapezoid_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The plan's band: uniform σ over σ0 ± 4.5 s_σ, trapezoid, S_λ(1/σ)·λ² (plan line 239), written here again."""
    half = 0.5 * ref.FWHM_UM
    delta_sigma = 1.0 / (ref.LAM0_UM - half) - 1.0 / (ref.LAM0_UM + half)
    s_sigma = delta_sigma / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    sigma = np.linspace(1.0 / ref.LAM0_UM - 4.5 * s_sigma, 1.0 / ref.LAM0_UM + 4.5 * s_sigma, n)
    lam = 1.0 / sigma
    s_lam = ref.FWHM_UM / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    w = np.exp(-0.5 * ((lam - ref.LAM0_UM) / s_lam) ** 2) * lam * lam
    w[0] *= 0.5
    w[-1] *= 0.5
    return lam, w / w.sum()


def dense_nodes(fr: ref.Frame, extra: int = 0) -> tuple:
    u = abs(fr.a_x * fr.d) / (ref.LAM0_UM * 1e-3 * ref.F_MM)
    return ref.gl_nodes(fr.a_x, 10 + int(3.3 * u) + extra), ref.gl_nodes(fr.a_y, 8 + extra // 2)


class Reference:
    """Dense maps of a frame on a job's detector pixels, cached per frame (they cost about 10 s)."""

    def __init__(self, half: float = 8.0) -> None:
        self.beam = ref.Beam()
        self.half = half
        self.lam, self.wl = ref.spectrum_nodes()
        self.cache: dict[tuple, tuple] = {}

    def pixels(self, n: int, d: float, fr: ref.Frame) -> tuple:
        dx = 2.0 * self.half / n
        c = (np.arange(n) - n // 2) * dx
        rows, cols = np.meshgrid(c, c, indexing="ij")
        s = fr.a_x * abs(1.0 - max(fr.s_a, fr.s_b) / ref.F_MM)
        keep = np.hypot(np.abs(cols - d / 2.0) - d / 2.0, np.abs(rows)) <= 0.5 * s + 2.4 * 2.0
        return rows, cols, keep

    def dense(self, n: int, d_um: float, delta_um: float) -> tuple:
        key = (n, d_um, delta_um)
        if key not in self.cache:
            d, delta = d_um * 1e-3, delta_um * 1e-3
            fr = ref.Frame(0.2, 0.2, d, dt=(d - delta) / 2.0, trombone=True)
            rows, cols, keep = self.pixels(n, d, fr)
            j, ia, ib = ref.cross_terms(fr, cols[keep], rows[keep], self.beam, self.lam, self.wl, nodes=dense_nodes(fr))
            if len(self.cache) > 8:
                self.cache.clear()
            self.cache[key] = (fr, rows, cols, keep, j, ia, ib)
        return self.cache[key]


def compare(result, d_um: float, delta_um: float, reference: Reference, *, mid: bool = True) -> dict:
    n = result.det.nx
    fr, rows, cols, keep, jd, iad, ibd = reference.dense(n, d_um, delta_um)
    quarter = 0.25

    def full(values: np.ndarray, dtype) -> np.ndarray:
        out = np.zeros(cols.shape, dtype)
        out[keep] = values
        return out

    j_ref = quarter * full(jd, np.complex128)
    ia_ref, ib_ref = quarter * full(iad, np.float64), quarter * full(ibd, np.float64)
    i_ref = ia_ref + ib_ref + 2.0 * j_ref.real
    ia_job, ib_job = result.arm_intensity[0], result.arm_intensity[1]
    m_job = result.mutual[(0, 1)]
    i_job = ia_job + ib_job + 2.0 * m_job.real
    total = ia_job + ib_job
    v_job = 2.0 * np.abs(m_job) / np.where(total > 0, total, np.inf)
    v_ref = 2.0 * np.abs(j_ref) / np.where(ia_ref + ib_ref > 0, ia_ref + ib_ref, np.inf)
    tol = 0.02 * np.maximum(v_ref, 0.2)
    out = {
        "d_um": d_um,
        "delta_um": delta_um,
        "m": list(result.m),
        "n_sigma": result.n_sigma,
        "n_nodes": result.n_nodes,
        "n_replays": result.n_replays,
        "wall_s": result.seconds["total"],
        "warnings": result.warnings,
        "defects": list(result.defects),
        "config": result.config.key(),
    }
    for frac in GATES:
        gate = i_ref >= frac * i_ref.max()
        out[f"v_usage_{frac:g}"] = float(np.where(gate, np.abs(v_job - v_ref) / tol, 0.0).max())
        out[f"v_err_{frac:g}"] = float(np.abs(v_job - v_ref)[gate].max())
    stride = n // 64
    i64 = i_ref[::stride, ::stride]
    out["v_usage_64"] = float(
        np.where(i64 >= 0.1 * i64.max(), (np.abs(v_job - v_ref) / tol)[::stride, ::stride], 0.0).max()
    )
    fit = float(np.sum(i_job * i_ref) / np.sum(i_ref * i_ref))
    out["i_rel_noscale"] = float(np.linalg.norm(i_job - i_ref) / np.linalg.norm(i_ref))
    out["i_rel_fit"] = float(np.linalg.norm(i_job / fit - i_ref) / np.linalg.norm(i_ref))
    out["i_frame_over_bright"] = float(i_ref.max() / (ia_ref + ib_ref).max())
    out["mutual_rel"] = float(np.linalg.norm(m_job - j_ref) / max(np.linalg.norm(j_ref), 1e-300))
    out["mutual_rel_conj"] = float(np.linalg.norm(m_job - np.conj(j_ref)) / max(np.linalg.norm(j_ref), 1e-300))
    overlap = math.exp(-((d_um * 1e-3) ** 2) / (2.0 * 2.0 * 2.0))
    out["v_area_job"] = 2.0 * abs(complex(np.sum(m_job))) / float(np.sum(total)) / overlap
    out["v_area_ref"] = ref.v_area(jd, iad, ibd, d_um * 1e-3)
    out["v_area_usage"] = abs(out["v_area_job"] - out["v_area_ref"]) / (0.02 * max(out["v_area_ref"], 0.2))
    if mid:
        a = fr.a_x
        lam_m, wl_m = trapezoid_nodes(result.n_sigma)
        nodes = (ref.midpoint_nodes(a, result.m[0]), ref.midpoint_nodes(a, result.m[1]))
        jm, iam, ibm = ref.cross_terms(fr, cols[keep], rows[keep], reference.beam, lam_m, wl_m, nodes=nodes)
        j_mid = quarter * full(jm, np.complex128)
        i_mid = quarter * full(iam + ibm, np.float64) + 2.0 * j_mid.real
        t_mid = quarter * full(iam + ibm, np.float64)
        v_mid = 2.0 * np.abs(j_mid) / np.where(t_mid > 0, t_mid, np.inf)
        out["i_rel_vs_mid"] = float(np.linalg.norm(i_job - i_mid) / np.linalg.norm(i_mid))
        out["mutual_rel_vs_mid"] = float(np.linalg.norm(m_job - j_mid) / max(np.linalg.norm(j_mid), 1e-300))
        for frac in GATES:
            gate = i_ref >= frac * i_ref.max()
            out[f"v_usage_vs_mid_{frac:g}"] = float(np.where(gate, np.abs(v_job - v_mid) / tol, 0.0).max())
    return out


def line(tag: str, r: dict) -> str:
    return (
        f"{tag:30s} d={r['d_um']:7.1f} D={r['delta_um']:7.4f} M={r['m'][0]}x{r['m'][1]} N={r['n_sigma']} "
        f"env={r['n_nodes']} "
        f"V@10%={r['v_usage_0.1']:.3f} (64²:{r['v_usage_64']:.3f}, vs-mid {r.get('v_usage_vs_mid_0.1', -1):.3f}) "
        f"@7%={r['v_usage_0.07']:.3f} @5%={r['v_usage_0.05']:.3f} (vs-mid {r.get('v_usage_vs_mid_0.05', -1):.3f}) "
        f"@1%={r['v_usage_0.01']:.3f} (vs-mid {r.get('v_usage_vs_mid_0.01', -1):.3f}) @.1%={r['v_usage_0.001']:.3f} "
        f"(vs-mid {r.get('v_usage_vs_mid_0.001', -1):.3f}) area={r['v_area_job']:.5f}/{r['v_area_ref']:.5f} "
        f"use {r['v_area_usage']:.3f} "
        f"I={r['i_rel_noscale']:.2e} fit={r['i_rel_fit']:.2e} vs-mid={r.get('i_rel_vs_mid', -1):.2e} "
        f"J={r['mutual_rel']:.2e} J-mid={r.get('mutual_rel_vs_mid', -1):.2e} conj={r['mutual_rel_conj']:.2e} "
        f"frame/bright={r['i_frame_over_bright']:.3f} wall={r['wall_s']:.0f}"
    )


def scene_of(d_um: float, delta_um: float):
    return bs.s_ts(d_um, bs.delta_t_for_opd_mm(delta_um, d_um))


def run_frame(ckpt, reference: Reference, tag: str, d_um: float, delta_um: float, config: JobConfig) -> dict:
    key = {"rev": REV, "tag": tag, "d": d_um, "delta": delta_um, "config": config.key()}
    found = ckpt.get(key)
    if found is not None:
        print(line(tag, found), flush=True)
        return found
    result = run_scene(scene_of(d_um, delta_um), config)
    row = compare(result, d_um, delta_um, reference)
    print(line(tag, row), flush=True)
    return ckpt.put(key, row)


def final_configs() -> dict[str, JobConfig]:
    detail = e2.load_detail("S-TS")
    return {c["label"]: e2.config_from(c["final"]) for c in detail["cases"] if c.get("final")}


def config_for(d_um: float, delta_um: float, finals: dict[str, JobConfig], given: JobConfig | None) -> JobConfig:
    if given is not None:
        return given
    if not finals:
        raise SystemExit("E2.S-TS has no final combination here yet: merge int/bench, or pass --config")
    cases = {c.label: c.scene.scan for c in e2.scene_cases("S-TS")}
    best = min(finals, key=lambda label: abs(cases[label]["d_um"] - d_um))
    return finals[best]


def frames(ckpt, reference, given) -> None:
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in LISTED + OFF_GRID:
        tag = "listed" if (d_um, delta_um) in LISTED else "off-grid"
        run_frame(ckpt, reference, tag, d_um, delta_um, config_for(d_um, delta_um, finals, given))


def dark(ckpt, reference, given) -> None:
    """L0 at the same M and N_σ on the dark frames: what of the error is L1′ + L3 and what is the sampling rule."""
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in DARK:
        base = config_for(d_um, delta_um, finals, given)
        run_frame(ckpt, reference, "dark L0", d_um, delta_um, replace(base, levels=BRUTE, n_env=None, l3_rule=False))


def lut_grid(ckpt, reference, given) -> None:
    """The dark frames with L3's LUT finer and with L1′ and no L3: linear interpolation's h²/8·Γ″ is what they read."""
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in DARK[:3]:
        base = config_for(d_um, delta_um, finals, given)
        for per in (128, 256, 512):
            run_frame(ckpt, reference, f"LUT per FWHM {per}", d_um, delta_um, replace(base, lut_per_fwhm=per))
        run_frame(ckpt, reference, "L1′ no L3", d_um, delta_um, replace(base, levels=base.levels - {"L3"}))


def levels(ckpt, reference, given) -> None:
    """L0 and L1′ + L3 at each node count, on the frames where both coherences act, at every gate."""
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in (
        (133.0, 4.0),
        (133.0, 4.0 + LAM / 8.0),
        (400.0, 4.0),
        (663.0, 2.0),
        (1391.0, 0.0),
        (1391.0, 2.0),
    ):
        base = config_for(d_um, delta_um, finals, given)
        run_frame(ckpt, reference, "L0", d_um, delta_um, replace(base, levels=BRUTE, n_env=None, l3_rule=False))
        for n_env in (1, 2, 3, 5):
            run_frame(ckpt, reference, f"L1′+L3 env={n_env}", d_um, delta_um,
                      replace(base, levels=EXTENT, n_env=n_env, l3_rule=False))  # fmt: skip


def fourstep(ckpt, given) -> None:
    """The driver's own 4-step row, the job and its dense integrals, on frames where the fringe's phase differs."""
    base = given or replace(e2.scan_config(bs.s_ts(133.0)), field_n=256, det_n=256)
    for d_um, delta_um in ((133.0, 4.0), (400.0, 4.0), (133.0, 4.1715), (133.0, 5.2338), (0.0, 5.2338), (66.0, 4.1559)):
        key = {"rev": REV, "fourstep": [d_um, delta_um], "config": base.key()}
        row = ckpt.get(key)
        if row is None:
            row = ckpt.put(key, e2.four_step_row(d_um, delta_um, base))
        print(json.dumps(row, ensure_ascii=False), flush=True)


def l5(ckpt, reference, given) -> None:
    """L5 with a spectrum: J × 1 and J × −1, against the reference and L0 at the same grids."""
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in (
        (133.0, 4.0),
        (133.0, 4.0 + LAM / 8.0),
        (400.0, 4.0),
        (663.0, 2.0),
        (1391.0, 0.0),
        (1391.0, 2.0),
    ):
        base = config_for(d_um, delta_um, finals, given)
        with_l5 = replace(base, levels=base.levels | {"L5"})
        tag = "L5+spectrum"
        try:
            run_frame(ckpt, reference, tag, d_um, delta_um, with_l5)
            run_frame(ckpt, reference, tag + " J×−1", d_um, delta_um, replace(with_l5, l5_j_scale=-1.0))
            run_frame(ckpt, reference, tag + " J×0.9", d_um, delta_um, replace(with_l5, l5_j_scale=0.9))
        except LevelNotAvailable as ex:
            print(f"{tag} d={d_um} D={delta_um}: refused: {ex}", flush=True)


def brute(ckpt, reference, given) -> None:
    finals = {} if given is not None else final_configs()
    for d_um, delta_um in ((133.0, 4.0), (133.0, 4.0 + LAM / 8.0)):
        base = config_for(d_um, delta_um, finals, given)
        run_frame(ckpt, reference, "brute ray L0", d_um, delta_um,
                  replace(base, levels=BRUTE, n_env=None, surface_model="ray", l3_rule=False))  # fmt: skip


def signature() -> None:
    scene = resolved(bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0)))
    for arm in scene.arms_at(scene.detector.id):
        print(" ".join(arm.signature), flush=True)
    want = (
        "BS1:T M_A:R Ta1:R Ta2:R Ta3:R Ta4:R BS2:R D1",
        "BS1:R M_B:R Tb1:R Tb2:R Tb3:R Tb4:R BS2:T D1",
    )
    print("plan §6.4b:", want, flush=True)
    for part in scene.parts:
        print(part.id, part.kind, tuple(round(x, 6) for x in part.position), tuple(round(x, 6) for x in part.normal),
              part.radius_mm, flush=True)  # fmt: skip


def plant(ckpt, reference, given) -> None:
    """The estimators here must trip: M = 3 × 3, N_σ too few, no beam shift, no τ on a large shear."""
    base = given or JobConfig(field_n=128, det_n=256, levels=EXTENT, n_env=1, surface_model="straight")
    d_um, delta_um = 133.0, 4.0 + LAM / 8.0
    run_frame(ckpt, reference, "plant M=3x3", d_um, delta_um, replace(base, m=(3, 3)))
    run_frame(ckpt, reference, "plant N=4 L0", d_um, delta_um, replace(base, levels=BRUTE, n_env=None, n_sigma=4))
    run_frame(
        ckpt, reference, "plant no τ (L1)", 1391.0, 2.0, replace(base, levels=frozenset({"L1", "L2", "L3", "L4"}))
    )
    run_frame(ckpt, reference, "plant no_beam_shift", d_um, delta_um,
              replace(base, levels=BRUTE, n_env=None, defect="no_beam_shift"))  # fmt: skip


def rule_table() -> None:
    """M and N_σ of the listed frames from the plan's text (lines 239-241, 249-258), written here again, no job."""
    half = 0.5 * ref.FWHM_UM
    delta_sigma = 1.0 / (ref.LAM0_UM - half) - 1.0 / (ref.LAM0_UM + half)
    s_sigma = delta_sigma / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    lam_min = 1.0 / (1.0 / ref.LAM0_UM + 4.5 * s_sigma)
    delta_fwhm = 4.0 * math.log(2.0) / math.pi / delta_sigma
    a, f, w = 0.2, ref.F_MM, 2.0
    print(f"s_sigma {s_sigma:.5f}, lam_min {lam_min:.5f}, Delta_FWHM {delta_fwhm:.4f}", flush=True)
    for d_um, delta_um in LISTED:
        fr = ref.Frame(a, a, d_um * 1e-3, dt=(d_um - delta_um) * 1e-3 / 2.0, trombone=True)
        alpha = 0.5 * a / f
        u = a * (d_um * math.cos(alpha) + abs(delta_um) * math.sin(alpha)) / f * 1e-3 / (lam_min * 1e-3)
        sw = a * abs(1.0 - max(fr.s_a, fr.s_b) / f) / w
        quad = 3 if (u <= 0.05 and sw <= 0.2) else 5 if (u <= 0.2 and sw <= 0.5) else 15
        m = max(quad, math.ceil(18.0 * math.sqrt(u)), math.ceil(2.0 * u) + 1) if u > 0.2 else quad
        d_max = abs(delta_um) + d_um * alpha  # the emitter's τ at its edge; the pixel range adds under 1e-3 µm here
        n = math.ceil(9.0 * s_sigma * (d_max + 3.0 * delta_fwhm)) + 1
        print(f"({d_um:g}, {delta_um:g}): u {u:.4f}, S/w {sw:.4f}, M_x {m}, D_max {d_max:.3f}, N_sigma {n}", flush=True)


def _mid_maps(beam: ref.Beam, fr: ref.Frame, eta: np.ndarray, zeta: np.ndarray, m: tuple[int, int], n: int) -> tuple:
    lam, wl = trapezoid_nodes(n)
    nodes = (ref.midpoint_nodes(0.2, m[0]), ref.midpoint_nodes(0.2, m[1]))
    j, ia, ib = ref.cross_terms(fr, eta, zeta, beam, lam, wl, nodes=nodes)
    return ia + ib + 2.0 * j.real, 2.0 * np.abs(j) / (ia + ib)


def window_frames(ckpt, given) -> None:
    """The window frames, and F17a's N = 21 alias: true V is 0 (γ at 49 µm is 1e-42), so the job's V is the reading."""
    finals = {} if given is not None else final_configs()
    edge, alias = 49.5415, 48.9585
    for d_um, delta_um, n_fixed in (
        (1391.0, edge, None),
        (1391.0, alias, None),
        (133.0, alias, None),
        (133.0, alias, 21),
    ):
        base = config_for(d_um, delta_um, finals, given)
        config = base if n_fixed is None else replace(base, n_sigma=n_fixed)
        key = {"rev": REV, "window": [d_um, delta_um, n_fixed], "config": config.key()}
        row = ckpt.get(key)
        if row is None:
            result = run_scene(scene_of(d_um, delta_um), config)
            total = result.arm_intensity[0] + result.arm_intensity[1]
            overlap = math.exp(-((d_um * 1e-3) ** 2) / 8.0)
            area = 2.0 * abs(complex(np.sum(result.mutual[(0, 1)]))) / float(np.sum(total)) / overlap
            row = ckpt.put(key, {"m": list(result.m), "n_sigma": result.n_sigma, "v_area": area})
        print(f"window d={d_um:g} D={delta_um:g} N fixed {n_fixed}: {row}", flush=True)


def ladder(reference: Reference) -> None:
    """The δσ and M rows of ``E2.S-TS``'s table from the reference's own fields, trapezoid and midpoint against the same
    at the base's N_σ and M on the 256² pixels. No job, so what these rows read is the sampling, as the protocol says.
    """
    beam = reference.beam
    rows = [
        (133.0, 4.0, (31, 5), 13, (31, 5), 25, "1.295e-06 0.0003"),
        (133.0, 4.0, (31, 5), 10, (31, 5), 25, "5.836e-06 0.0010"),
        (133.0, 4.0, (31, 5), 7, (31, 5), 25, "6.172e-03 0.8773"),
        (400.0, 4.0, (31, 5), 7, (31, 5), 25, "1.297e-03 0.5575"),
        (663.0, 2.0, (31, 5), 7, (31, 5), 24, "2.398e-04 0.0465"),
        (1391.0, 0.0, (44, 5), 7, (44, 5), 23, "4.912e-05 0.0134"),
        (133.0, 4.0, (15, 5), 25, (31, 5), 25, "6.212e-04 0.0685"),
        (133.0, 4.0, (11, 4), 25, (31, 5), 25, "1.209e-03 0.1456"),
        (133.0, 4.0, (8, 2), 25, (31, 5), 25, "2.236e-03 0.2945"),
        (400.0, 4.0, (12, 2), 25, (31, 5), 25, "3.686e-03 0.6445"),
        (1391.0, 0.0, (22, 2), 23, (44, 5), 23, "2.308e-03 0.7581"),
        (133.0, 4.0, (31, 5), 25, (31, 31), 25, "3.722e-04 4.50e-05"),
    ]
    print("frame: M N vs base M N: dI dV_usage | lane", flush=True)
    for d_um, delta_um, m, n, base_m, base_n, lane in rows:
        d, delta = d_um * 1e-3, delta_um * 1e-3
        fr = ref.Frame(0.2, 0.2, d, dt=(d - delta) / 2.0, trombone=True)
        rows_px, cols, keep = reference.pixels(256, d, fr)

        i_a, v_a = _mid_maps(beam, fr, cols[keep], rows_px[keep], m, n)
        i_b, v_b = _mid_maps(beam, fr, cols[keep], rows_px[keep], base_m, base_n)
        gate = i_b >= 0.1 * i_b.max()
        use = float((np.abs(v_a - v_b) / (0.02 * np.maximum(v_b, 0.2)))[gate].max())
        rel = float(np.linalg.norm(i_a - i_b) / np.linalg.norm(i_b))
        print(f"({d_um:g}, {delta_um:g}): {m} {n} vs {base_m} {base_n}: {rel:.3e} {use:.4f} | lane {lane}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ladder", action="store_true", help="the table's δσ and M rows from the reference's fields")
    parser.add_argument("--rule", action="store_true", help="M and N_σ of the listed frames from the plan's text")
    for name in (
        "frames",
        "dark",
        "lut",
        "levels",
        "fourstep",
        "window",
        "l5",
        "brute",
        "signature",
        "plant",
        "report",
    ):
        parser.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--config", help="JSON fields of JobConfig; default the lane's final combinations")
    args = parser.parse_args()
    if args.signature:
        signature()
        return
    if args.rule:
        rule_table()
        return
    ckpt = common.checkpoint(EXP)
    if args.report:
        for entry in ckpt._entries.values():
            print(json.dumps(entry["value"], ensure_ascii=False))
        return
    given = None
    if args.config:
        fields = {"surface_model": "straight", "levels": sorted(EXTENT), **json.loads(args.config)}
        fields["levels"] = frozenset(fields["levels"])
        given = JobConfig(**fields)
    reference = Reference()
    with common.cpu_slots(1):
        if args.window:
            window_frames(ckpt, given)
        if args.ladder:
            ladder(reference)
        if args.frames:
            frames(ckpt, reference, given)
        if args.dark:
            dark(ckpt, reference, given)
        if args.lut:
            lut_grid(ckpt, reference, given)
        if args.plant:
            plant(ckpt, reference, given)
        if args.levels:
            levels(ckpt, reference, given)
        if args.fourstep:
            fourstep(ckpt, given)
        if args.l5:
            l5(ckpt, reference, given)
        if args.brute:
            brute(ckpt, reference, given)


if __name__ == "__main__":
    main()
