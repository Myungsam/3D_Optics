"""E2: samples and time of the whole fringe job (plan line 406, protocol 415-417); lane sheet p0-samples and T3.

**A scene lane reads this first.** One command per job; everything resumes from checkpoints after a crash.

    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --list              # cases, what the rules choose
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --accuracy          # one-factor protocol, all cases
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --accuracy --case 1 # one case (index from --list)
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --negatives         # this scene's planted defects
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --scans             # envelope scans, 4-step
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --brute             # L0 + surface_op.ray, final grid
    uv run python scripts/bench_p0/e2_samples.py --scene S-S --l5 --case 8        # measure L5 on one case
    uv run python scripts/bench_p0/e2_samples.py --scene S-S --adopt-l5 --case 8  # its final takes L5, if it passed
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --direct            # 225×3×2, 45×21×2, time split
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --timed             # final combination, 5 cold runs
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --stamp             # final_commit from the checkpoints
    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --case 1 --one '{"field_n": 256, "n_env": 3}'
    uv run python scripts/bench_p0/e2_samples.py --proof                          # this lane's proof: results/E2.core

``--scene`` takes the plan's names: S-T, S-S, S-D, S-L, S-L-B, S-TS, and the extras S-EV, S-W, S-EV-lowtilt,
S-W-lowtilt, S-LI, S-L-AL, S-ML. ``--accuracy``, ``--negatives``, ``--scans``, ``--brute`` and ``--direct`` each add to
the scene's ``results/E2.<scene>.json`` (``E2x.`` for the extras), so run them one after the other; ``--scene`` alone
runs all but ``--direct``. A change to the job's numbers bumps ``REV``, which every checkpoint key holds. Take cases,
negative controls and limits from here; what is only your scene's goes in your own ``e2_scene_<scene>.py``, which can
call ``run_case``, ``score``, ``protocol_case``. Long runs go in the background; this script takes
``common.cpu_slots(1)`` itself. ``OPTRAY_BENCH_QUICK=1`` is a smoke test on the smallest grids, and its files go
elsewhere.

Reading a result: ``criteria`` has the worst value per kind against its limit, every case is in ``params.cases`` and the
protocol's table in ``results/E2.<scene>.detail.json``. ``proposals`` holds ``ac38.<scene>.*``, the numbers to pin.
**Times are provisional and single-threaded until the lead's drain** (``--timed`` under ``OPTRAY_BENCH_OFFICIAL=1``); do
not set that variable. A failure honestly reported is a result. If 60 s looks out of reach, report the table: never
lower a limit, shrink a scan or drop a case. L6 raises until the lead adds it to ``proto/accel.py`` (your request goes
to the lead; recovery order L1′, L5, L6).

L5 (plan line 286, ``accel`` docstring) is optional and taken per case only after measurement. ``--l5`` runs that case's
final grid three ways: L0, every emitter replayed (brute force); L5; L5 with a planted wrong J. It records the pair's
``|I|`` rel L2 against brute force (limit 5e-3), V per pixel against brute force and against the dense reference (limit
usage 1, F41: area V alone passes these defects), ``l5_validity`` over the emitter range and past it, and which wrong J
the comparison catches. The sign of J shows only away from a whole number of wavelengths, so S-S's negative controls
run J × −1 at d + λ/4. ``--adopt-l5`` then writes L5 into that case's final combination, and refuses a case that has
not passed; ``--accuracy`` keeps an adoption. A job without L5 keeps every checkpoint: nothing about L5 enters its key.

The protocol (plan line 415)
    Base point: field 512², detector 1024², δσ rule ÷ 2, N_env = N_σ (L0), M = max(31, rule) × max(3, rule), each case.
    It runs on the straightened mirror path where one exists, since that is 15× faster and the same field to 7e-7
    (``accel.straight_path``); ``--brute`` closes the loop against ``surface_op.ray``. One factor at a time goes down
    its ladder (``LADDERS``) until the change from the base passes ¼ of the tolerance (``QUARTER``): V per pixel
    ``usage ≤ 0.25`` of ``0.02·max(V, 0.2)``, ``|I|`` rel L2 ``≤ 1.25e-3``. A field grid the tilt rule refuses ends its
    ladder (``GridRuleViolation``).

    A detector grid takes no job: every pixel of a coarser detector computes what the same pixel of the base does, so
    a job could only read 0. ``detector_row`` judges the image a grid gives from the base map itself: its samples
    reconstructed onto the base grid by ``DET_KERNEL`` against the base, I and per-pixel V, and the area V of the coarse
    sum. The kernel decides what enough means. It is the cubic B-spline the job reads its own fields with: Fourier would
    pass anything above 2 px per fringe and a 16² detector (``I`` 2e-5 on S-T), and nobody sees that image; bilinear,
    what a screen does, fails 1024² itself on S-T's fringes. Both are kept beside it in the row, not gating.
    ``det_controls`` must fail: 16², and a grid below 2 px per fringe where the scene has fringes. The final detector is
    the lowest passing grid, and the job's Nyquist test promotes it on top.

    The final combination takes the lowest passing field, detector and N_env, with the **rule's** M and δσ: the M and δσ
    ladders measure the rule's margin, they do not lower it (plan line 285: 규칙 위반 불가). The N_env ladder runs with
    L3's 0.05 rad test off to see the true error; the final combination obeys it (``JobConfig.l3_rule``), so on a lens
    arm it can end with more nodes than the ladder chose, or L3 off (``lut_rule`` in the row says which, F26). It runs
    against the base and against the §6 reference (``proto/references.py``, independent of the job), which the limits
    below judge.

Limits (never relaxed; plan 276, 406, §6)
    V per pixel ``usage ≤ 1`` on pixels with ``I ≥ 10 %`` of the peak; area V ``≤ 0.02·max(V_ref, 0.2)``; intensity vs
    the dense reference rel L2 ``≤ 5e-3``; final vs brute force rel L2 ``≤ 5e-3``; envelope width and peak ``±2 %``
    (peak ``≤ 1 µm`` absolute, §6.5); completion ``≤ 60 s``, worst of 5 cold runs, exclusive (official only).

Per scene (``scene.v_kind`` picks the metrics in ``score``)
    S-T, S-D: V per pixel, spacing and demodulated V when fringes exist. Demodulated V has two gates: the job against
    the dense reference through the same estimator (``v_demod_usage``), fair to the job and blind to the estimator; and
    the job against the exact map at σ_f = ``DEMOD_GATE_WIDTH``·f with the background removed (``v_demod_wide_usage``),
    where the estimator alone stays inside the limit. At 0.2f its own bias does not, so ``v_demod_bias_usage`` is a
    note, not a gate. ``--scans``: the OPD scan's FWHM, far frames, Δ_peak, W, V_peak. S-S, S-TS: area V with the
    overlap removed, V per pixel,
    intensity; S-TS also 4-step. S-L-B: ``--scans`` holds the envelope's FWHM against brute force. S-L, S-L-AL, S-ML,
    S-L-B: ``mutual`` V against ``targets["v_ray"]`` where the scene has one. The §6 reference does not cover a lens
    arm, so intensity there is judged against the base and ``--brute``; E1e owns the phase map.

Rows that cannot fail
    A row that reads 0 by construction tests nothing: it leaves ``criteria`` and ``notes_ko`` says why, as
    ``det_controls`` does, and the frame's other rows stay (``frame_not_applicable``). V rows where the arms are one
    path (``arms_identical``: V = 1 for any samples; S-T α = 0, S-S and S-TS d = 0, S-W, S-W′) or where the coherence
    window has emptied the lit pixels (V = 0 for any samples). ``최종 vs 기준점`` where the final differs from the base
    only in ``det_n``. A rung equal to the base (``m_scale = 1`` once the rule's M is past the base's floor) runs no job
    and goes in ``not_applicable_rows``.

A verdict from here is a proposal: ``미완료`` until a timed official run, then ``합격``, ``복구`` when L1′ is in the
final combination, or ``사용자 보고`` with the table when a limit fails, 60 s among them (plan row E2, RK2).

The official run (``run_timed``) reads ``final`` from ``results/``, no checkpoint, and refuses to start on a result it
cannot stand behind (``timed_refusals``): a scene case with no final combination, or a final written before a change to
``JOB_SOURCES``. ``write_scene_result`` records each final's own commit as ``final_commit``, from its checkpoint entry;
``--stamp`` adds it to a result written before it existed, and changes nothing else. A job change that moves numbers
bumps ``REV``, so its finals run again. One that moves none goes in ``NO_NUMBER_CHANGE`` after re-running a final
against its stored row. A change to this file alone does not count: scoring moves no job's number.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import common
import numpy as np
from proto import metrics as mt
from proto import references as rf
from proto.accel import LevelNotAvailable
from proto.fringe_job import FringeResult, GridRuleViolation, JobConfig, l5_validity, plan_job, run_scene
from proto.scene_path import lens_values
from scipy import ndimage, signal

from optray.wave import fft as wfft
from tests.data import bench_scenes as bs
from tests.data.bench_scenes import SCAN_CASES, Scene, delta_t_for_opd_mm

REV = "e2-2"  # goes in every checkpoint key: a change to the job's numbers must change this
REV_BY_SCENE = {"S-LI": "e2-3"}  # a scene whose numbers moved alone: EmitterFields' distance, 1/r0 between its arms
EXTRAS = ("S-EV", "S-W", "S-LI", "S-EV-lowtilt", "S-W-lowtilt", "S-L-AL", "S-ML")
REF_N = 64  # reference grid; every detector grid here is a multiple, so pixels coincide
TIMED_RUNS = 5
TIMED_WORKERS = {  # job threads when --workers gives none, and why. The budget caps threads; it does not ask for them
    "S-L-B": (
        1,
        "공식 시간은 작업자 1개로 잰다. 모든 파장이 build이고 build는 GIL을 잡아 스레드 풀이 오히려 느리다. "
        "작업자 4개는 첫 공식 실행에서 최대 70.6 s(55950f0), 같은 PC의 단발 비교에서 1개 28 s, 2개 29 s, 4개 50 s이고 "
        "지도 비트는 모두 같다.",
    ),
}
TIMED_TABLE = "공식 측정, 프레임별 5회 최대:"
LIMIT_S = 60.0
LIMIT_I = 5e-3
PEAK_ABS_UM = 1.0  # plan §6.5, [ac35].tol_abs_peak_um
DIM_FRAC = 1e-3  # the pixels of the plan's lit test (line 268), for the 10 % threshold's margin
FRINGE_V_MIN = 0.2  # below this on every lit pixel a frame has no fringe to fit: the window's frames
DEMOD_GATE_WIDTH = 0.4  # σ_f/|f| of the absolute demodulated gate, background removed: worst estimator alone 0.74
ARMS_SAME_MM = 1e-9  # two arms' unfolded maps this close are one path
JOB_SOURCES = tuple(f"scripts/bench_p0/proto/{name}.py" for name in ("fringe_job", "accel", "references"))
NO_NUMBER_CHANGE = {  # commits that touched JOB_SOURCES and moved no number of a job already running
    "05f4b702462817574eee2eec0aac82b4aa9eac24": "L5 and L3's rule, both off unless a job asks for them",
    "17a3a2b31c733bd8627bbbe226efb8e957480aa2": "a docstring",
    "2da2cd1ab63944efef7afc5deb5c7b1051d9d00c": "S-LI's numbers only, and REV_BY_SCENE moved its rows",
    "5573af0c7a686cf72ca4c2ef6b4d5229fe88295b": "L5's check of J, which raises or does nothing",
}
DET_KERNEL = (
    "cubic B-spline with prefilter, mirror (compose.InterpMap's kernel)"  # what a detector row reconstructs with
)
DET_CONTROL_N = 16  # the coarsest detector a control takes
FRINGE_PX_MAX = 1e4  # above this many px per fringe a frame has no fringes at all
QUARTER = {"v_usage": 0.25, "i_rel_l2": LIMIT_I / 4.0}
BRUTE_LEVELS = frozenset({"L2", "L4"})  # L0 keeps L2 and L4: the same weights and the rule's own points
LEVELS_POINT = frozenset({"L1", "L2", "L3", "L4"})
LEVELS_EXTENT = frozenset({"L1", "L1p", "L2", "L3", "L4"})
LADDERS: dict[str, tuple[Any, ...]] = {
    "field_n": (256, 128),
    "det_n": (512, 256),
    "n_env": (9, 5, 3, 2, 1),
    "delta_sigma_div": (1.0, 0.75, 0.5),
    "m_scale": (1.0, 0.75, 0.5),
}


def exp_name(scene: str) -> str:
    return f"E2x.{scene}" if scene in EXTRAS else f"E2.{scene}"


@dataclass(frozen=True)
class Case:
    index: int
    label: str
    scene: Scene


def scene_cases(name: str) -> list[Case]:
    """The plan's scan points of a scene, ``bench_scenes.SCAN_CASES``, and the extra frames §6 names."""
    factory, kwargs_list = SCAN_CASES[name]
    cases = []
    for k, kwargs in enumerate(kwargs_list):
        label = ",".join(f"{a}={v:g}" for a, v in kwargs.items()) or "base"
        cases.append(Case(k, label, factory(**kwargs)))
    if name == "S-T":
        cases.append(Case(len(cases), "alpha_mrad=2,m1_offset_um=6", bs.s_t(2.0, 6.0)))  # centre 12 µm: F33's frame
    if name == "S-TS":
        for d, delta in ((400.0, 4.0), (663.0, 2.0)):
            cases.append(Case(len(cases), f"d_um={d:g},opd_um={delta:g}", bs.s_ts(d, delta_t_for_opd_mm(delta, d))))
    return cases


def map_dir(scene: str) -> Path:
    """Base maps for a restart: beside the checkpoints, outside the repo."""
    out = common.checkpoint(exp_name(scene)).path.parent / "e2_maps" / scene
    out.mkdir(parents=True, exist_ok=True)
    return out


# --- what a job's maps are worth ------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Maps:
    """A job's maps; ``at`` takes the common pixels of a coarser grid (pixel ``i`` at ``(i − n//2)·d``)."""

    ia: np.ndarray
    ib: np.ndarray
    mutual: np.ndarray
    n: int

    @classmethod
    def of(cls, result: FringeResult) -> Maps:
        ia = result.arm_intensity[0]
        ib = result.arm_intensity[-1] if len(result.arm_intensity) > 1 else np.zeros_like(ia)
        m = result.mutual.get((0, 1), np.zeros_like(ia, dtype=np.complex128))
        return cls(ia, ib, m, result.det.nx)

    def at(self, n: int) -> Maps:
        s = self.n // n
        if s * n != self.n:
            raise ValueError(f"detector {self.n} is not a multiple of {n}")
        return Maps(self.ia[::s, ::s], self.ib[::s, ::s], self.mutual[::s, ::s], n)

    @property
    def intensity(self) -> np.ndarray:
        return self.ia + self.ib + 2.0 * self.mutual.real

    @property
    def v_map(self) -> np.ndarray:
        return mt.v_map_from_mutual(self.mutual, self.ia, self.ib)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, ia=self.ia, ib=self.ib, mutual=self.mutual, n=self.n)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Maps:
        with np.load(path) as data:
            return cls(data["ia"], data["ib"], data["mutual"], int(data["n"]))


def change_from(run: Maps, base: Maps) -> dict[str, float]:
    """What the protocol's ¼ rule reads: both on the coarser grid's pixels."""
    n = min(run.n, base.n)
    a, b = run.at(n), base.at(n)
    i_base = b.intensity
    compare = mt.compare_v_pixels(a.v_map, b.v_map, i_base)
    return {"i_rel_l2": mt.rel_l2(a.intensity, i_base), "v_usage": compare.max_usage, "v_max_err": compare.max_abs_err}


def passes_quarter(change: dict[str, float]) -> bool:
    area = change.get("area_usage", 0.0) <= QUARTER["v_usage"]  # a detector row's coarse sum
    return area and change["v_usage"] <= QUARTER["v_usage"] and change["i_rel_l2"] <= QUARTER["i_rel_l2"]


def _reconstruct(samples: np.ndarray, n: int, order: int) -> np.ndarray:
    """``samples`` on ``n × n``: the grids share their pixels (``(i − n//2)·d``), so the fine index over the stride is
    the coarse index. ``mirror``, the boundary of the spline's prefilter."""
    position = np.arange(n) * samples.shape[0] / n
    rows, cols = np.meshgrid(position, position, indexing="ij")
    return ndimage.map_coordinates(samples, [rows, cols], order=order, mode="mirror", prefilter=order > 1)


def detector_row(base: Maps, n: int) -> dict[str, Any]:
    """What a detector of ``n × n`` gives, from the base map alone (module docstring). No job, so nothing to keep."""
    coarse = base.at(n)
    i_base, v_base = base.intensity, base.v_map
    i_coarse, v_coarse = coarse.intensity, coarse.v_map
    compare = mt.compare_v_pixels(_reconstruct(v_coarse, base.n, 3), v_base, i_base)
    area_base = mt.v_mutual(base.mutual, base.ia, base.ib)
    area_coarse = mt.v_mutual(coarse.mutual, coarse.ia, coarse.ib)
    fourier = signal.resample(signal.resample(i_coarse, base.n, axis=0), base.n, axis=1)
    return {
        "det_n": n,
        "no_job": True,
        "kernel": DET_KERNEL,
        "change": {
            "i_rel_l2": mt.rel_l2(_reconstruct(i_coarse, base.n, 3), i_base),
            "v_usage": compare.max_usage,
            "v_max_err": compare.max_abs_err,
            "area_usage": abs(area_coarse - area_base) / (mt.V_TOL_REL * max(area_base, mt.V_TOL_FLOOR)),
        },
        "other_kernels": {
            "i_rel_l2_bilinear": mt.rel_l2(_reconstruct(i_coarse, base.n, 1), i_base),
            "i_rel_l2_fourier": mt.rel_l2(fourier, i_base),
        },
    }


def fringes_survive(maps: Maps) -> tuple[bool, float]:
    """``score``'s test: does any lit pixel hold a fringe worth reading? ``(answer, largest V there)``. A frame the
    coherence window has emptied has a carrier in its geometry and nothing on the detector."""
    background = maps.ia + maps.ib
    largest = float(np.max(maps.v_map[background >= 0.1 * float(background.max())]))
    return largest >= FRINGE_V_MIN, largest


def det_controls(base: Maps, rule: dict[str, Any]) -> list[dict[str, Any]]:
    """Detectors that must fail ``passes_quarter``: 16², and the finest grid under 2 px per fringe at the band's short
    edge when the scene has fringes (``rule`` from ``rule_of``). A frame with no surviving fringe has nothing a
    sub-Nyquist grid could lose: that control is recorded as not applicable, with the reason."""
    grids = {16: "16²"}
    rows: list[dict[str, Any]] = []
    px = rule.get("nyquist_px_per_fringe")
    if px is not None and px < FRINGE_PX_MAX:
        n = rule["det_n"]
        while n > DET_CONTROL_N and px * n / rule["det_n"] >= 2.0:
            n //= 2
        survive, largest = fringes_survive(base)
        if survive:
            grids.setdefault(n, f"{n}², 무늬당 {px * n / rule['det_n']:.2f} px")
        else:
            reason = f"밝은 픽셀의 V 최대 {largest:.2e} < {FRINGE_V_MIN}: 잃을 무늬가 없다"
            rows.append({"title": f"{n}², 무늬당 {px * n / rule['det_n']:.2f} px", "not_applicable": reason})
    for n, title in grids.items():
        row = detector_row(base, n)
        rows.append({"title": title, "failed": not passes_quarter(row["change"]), **row})
    return rows


def has_reference(scene: Scene) -> bool:
    """The unfolded model of ``references`` applies: an LED, an ideal collimator first, mirrors and plates after it."""
    if scene.source.kind != "led" or any(p.kind == "lens_zmx" for p in scene.parts):
        return False
    return scene.parts[0].kind == "lens_ideal" and scene.name != "S-LI"


def reference_maps(scene: Scene, *, n: int = REF_N) -> rf.ReferenceMaps | None:
    return rf.UnfoldedScene(scene).pixel_maps(n) if has_reference(scene) else None


def score(result: FringeResult, scene: Scene, reference: rf.ReferenceMaps | None) -> dict[str, Any]:
    """Every §6 quantity of this scene from one job; absent where the scene has no reference for it."""
    maps = Maps.of(result)
    out: dict[str, Any] = {}
    i_map = maps.intensity
    src = scene.source
    if reference is not None:
        sub = maps.at(reference.mutual.shape[0])
        i_ref = reference.intensity
        scale = float(np.sum(sub.intensity * i_ref) / np.sum(i_ref * i_ref))
        out["i_rel_l2_ref"] = mt.rel_l2(sub.intensity / scale, i_ref)
        compare = mt.compare_v_pixels(sub.v_map, reference.v_map, i_ref)
        out["v_pixel_usage"] = compare.max_usage
        out["v_pixel_max_err"] = compare.max_abs_err
        out["v_pixel_n"] = compare.n_pixels
        dim = mt.compare_v_pixels(sub.v_map, reference.v_map, i_ref, frac=DIM_FRAC)
        out["v_pixel_usage_dim"] = dim.max_usage  # plan line 664: the 10 % threshold may come down once this is safe
        lit = i_ref >= 0.1 * float(i_ref.max())
        out["v_pixel_lit_max"] = float(np.max(sub.v_map[lit]))
        out["v_pixel_lit_max_ref"] = float(np.max(reference.v_map[lit]))
    if any(k in scene.v_kind for k in ("area", "mutual_area")) and reference is not None:
        model = rf.UnfoldedScene(scene)
        d_um, opd_um = model.shear_opd_um()
        d_mm = d_um * 1e-3
        out["v_area"] = mt.v_area(maps.mutual, maps.ia, maps.ib, shear_mm=d_mm, w_mm=src.w_mm)
        overlap = math.exp(-(d_mm * d_mm) / (2.0 * src.w_mm * src.w_mm))
        out["v_area_ref"] = reference.v_area / overlap
        out["v_area_ref_1d"] = rf.v_shear(d_um, opd_um, max(src.emitter_mm), model.f_mm, src.wl_um, src.fwhm_um)
        out["v_area_usage"] = abs(out["v_area"] - out["v_area_ref"]) / (0.02 * max(out["v_area_ref"], 0.2))
    if "mutual" in scene.v_kind:
        out["v_mutual"] = mt.v_mutual(maps.mutual, maps.ia, maps.ib)
        target = scene.targets.get("v_ray")
        if target is not None:
            out["v_ray"] = target
            out["v_mutual_dev"] = abs(out["v_mutual"] - target) / target
    alpha = float(scene.scan.get("alpha_mrad", 0.0)) * 1e-3
    if "demod" in scene.v_kind and alpha > 0.0 and reference is not None:
        # §6.1, §6.2 through the intensity alone. Two gates. The job and the reference through the same estimator,
        # because at 0.2f its low-pass has a bias of its own on a V that changes fast across the frame:
        # ``v_demod_bias_usage``, the reference through the estimator against the reference, does not gate, and nor does
        # ``v_demod_abs_usage``, the job through the estimator against the exact map. And the job against the exact map
        # at ``DEMOD_GATE_WIDTH``, where the same gate cannot hide a defect the estimator shares with the job.
        background = maps.ia + maps.ib
        if fringes_survive(maps)[0]:
            period = src.wl_um / (2.0 * math.sin(alpha))
            dx, dy = result.det.dx, result.det.dy
            estimate = mt.fringe_period(i_map, dx, dy, background)
            job = mt.demodulate(i_map, dx, dy, (estimate.fx_per_mm, estimate.fy_per_mm), background)
            dense = rf.UnfoldedScene(scene).pixel_maps(result.det.nx)
            dense_background = dense.arm_intensity[0] + dense.arm_intensity[1]
            dense_estimate = mt.fringe_period(dense.intensity, dx, dy, dense_background)
            carrier = (dense_estimate.fx_per_mm, dense_estimate.fy_per_mm)
            through = mt.demodulate(dense.intensity, dx, dy, carrier, dense_background)
            s = result.det.nx // reference.mutual.shape[0]
            out["fringe_period_um"] = estimate.period_um
            out["fringe_method"] = estimate.method
            out["fringe_period_ref_um"] = period
            out["fringe_period_dev"] = abs(estimate.period_um - period) / period
            out["v_demod_usage"] = mt.compare_v_pixels(job.v_map, through.v_map, dense.intensity).max_usage
            exact = reference.v_map
            lit = reference.intensity
            out["v_demod_abs_usage"] = mt.compare_v_pixels(job.v_map[::s, ::s], exact, lit).max_usage
            out["v_demod_bias_usage"] = mt.compare_v_pixels(through.v_map[::s, ::s], exact, lit).max_usage
            wide = {"relative_width": DEMOD_GATE_WIDTH}
            job_wide = mt.demodulate(i_map, dx, dy, (estimate.fx_per_mm, estimate.fy_per_mm), background, **wide)
            through_wide = mt.demodulate(dense.intensity, dx, dy, carrier, dense_background, **wide)
            out["v_demod_wide_usage"] = mt.compare_v_pixels(job_wide.v_map, dense.v_map, dense.intensity).max_usage
            out["v_demod_wide_bias_usage"] = mt.compare_v_pixels(
                through_wide.v_map, dense.v_map, dense.intensity
            ).max_usage
    return out


def arms_identical(scene: Scene) -> bool:
    """A balanced frame: the arms unfold to one map with no glass between them, so ``Δ_ab`` is 0 at every pixel, emitter
    and wavelength and V = 1 for any samples. False where the unfolded model does not apply."""
    if not has_reference(scene):
        return False
    model = rf.UnfoldedScene(scene)
    points, _ = model.detector_points(5)
    gap = model.arms[0].to_source(points) - model.arms[1].to_source(points)
    return model.glass_difference() is None and float(np.max(np.abs(gap))) <= ARMS_SAME_MM


def only_detector_differs(entry: dict[str, Any]) -> bool:
    """The final and the base are one job on two detectors, so ``change`` reads their common pixels as 0."""
    base, final = entry.get("base"), entry.get("final")
    if not base or not final:
        return False
    jobs = [{k: v for k, v in key.items() if k not in ("det_n", "m")} for key in (base, final)]
    return jobs[0] == jobs[1] and entry["base_row"]["m"] == entry["final_row"]["m"]


def frame_not_applicable(entry: dict[str, Any], scene: Scene) -> dict[str, str]:
    """``criteria_of``'s rows this frame cannot fail, each with its reason (module docstring). From the stored rows and
    the scene, so no job runs. A V row that reads over its limit stays: that row has failed."""
    row = entry.get("final_row") or {}
    s = row.get("score") or {}
    out: dict[str, str] = {}
    if only_detector_differs(entry):
        out["final_vs_base"] = (
            "최종과 기준점은 det_n만 다른 같은 작업이라 공통 픽셀이 같다. 검출면은 detector_row가 판정한다"
        )
    pinned = None
    if s.get("v_pixel_usage", 0.0) <= 1.0:
        if arms_identical(scene):
            pinned = "두 팔이 한 경로다(모든 픽셀, 발광점, 파장에서 OPD 0): 어떤 표본으로도 V = 1"
        elif s.get("v_pixel_lit_max") == 0.0 and not row.get("zero_mutual"):
            pinned = "결맞음 창이 밝은 픽셀을 모두 비웠다: 어떤 표본으로도 V = 0"
    if pinned is not None:
        out.update({key: pinned for key in ("v_pixel_usage", "v_area_usage") if key in s})
    return out


@dataclass(frozen=True, eq=False)
class CaseRun:
    """One finished job: its record, JSON data, and its maps when asked for."""

    config: JobConfig
    row: dict[str, Any]
    maps: Maps | None


def run_case(case: Case, config: JobConfig, reference: rf.ReferenceMaps | None, *, keep_maps: bool = False) -> CaseRun:
    """One job and its score."""
    result = run_scene(case.scene, config)
    row = result.record()
    row["score"] = score(result, case.scene, reference)
    row["wall_s"] = result.seconds["total"]
    return CaseRun(config, row, Maps.of(result) if keep_maps else None)


# --- the protocol ---------------------------------------------------------------------------------------------------


def _levels(scene: Scene) -> frozenset[str]:
    return LEVELS_EXTENT if max(scene.source.emitter_mm or (0.0, 0.0)) > 0.0 else LEVELS_POINT


def base_config(scene: Scene, rule_m: tuple[int, int]) -> JobConfig:
    """Plan line 415's base point; ``rule_m`` is what the rule picks for this frame. S-EV and S-W (``replay_runnable``
    False) run as written, each job recording the broken tilt rule among its defects (lane sheet: p0-e2-extra)."""
    src = scene.source
    extent = src.emitter_mm or (0.0, 0.0)
    m = (max(31, rule_m[0]) if extent[0] > 0.0 else 1, max(3, rule_m[1]) if extent[1] > 0.0 else 1)
    return JobConfig(
        field_n=max(512, scene.field_n),
        det_n=max(1024, scene.detector.n_px),
        levels=BRUTE_LEVELS,
        delta_sigma_div=2.0 if src.fwhm_um > 0.0 else 1.0,
        m=m if max(extent) > 0.0 else None,
        surface_model="straight",
        allow_tilt_violation=not scene.replay_runnable,
    )


def quick_config(scene: Scene) -> JobConfig:
    return JobConfig(
        field_n=128 if scene.field_n <= 256 else scene.field_n,
        det_n=128 if scene.detector.n_px <= 256 else scene.detector.n_px,
        surface_model="straight",
        levels=_levels(scene),
        n_env=1,
        allow_tilt_violation=not scene.replay_runnable,
    )


def rule_of(scene: Scene, config: JobConfig | None = None) -> tuple[tuple[int, int], dict[str, Any]]:
    """What the rules pick for this frame: from a plan at the scene's grids, no sum."""
    plan = plan_job(
        scene, config or JobConfig(surface_model="straight", allow_tilt_violation=not scene.replay_runnable)
    )
    return plan.m, {
        "m": list(plan.m),
        "extent_mm": list(scene.source.emitter_mm or (0.0, 0.0)),
        "rule": plan.rule.report(),
        "n_sigma_rule": plan.n_sigma_rule,
        "frames": {
            f"{a},{b}": {"d_max_um": f.d_max_um, "d_g_um": f.d_g_um, "window_um": f.window_um}
            for (a, b), f in plan.frames.items()
        },
        "field_tilt_rad": plan.field_tilt_rad,
        "det_n": plan.det.nx,
        "nyquist_px_per_fringe": None if plan.nyquist is None else plan.nyquist.px_per_fringe,
    }


def rev_of(name: str) -> str:
    return REV_BY_SCENE.get(name, REV)


def _key(scene: Scene, label: str, config: JobConfig, tag: str = "") -> dict[str, Any]:
    return {"rev": rev_of(scene.name), "scene": scene.name, "case": label, "tag": tag, "config": config.key()}


def _row_line(row: dict[str, Any]) -> str:
    if "refused" in row:
        return f"refused: {row['refused']}"
    change = row.get("change", {})
    if row.get("no_job"):
        return f"no job dI={change['i_rel_l2']:.2e} dV={change['v_usage']:.3f} dArea={change['area_usage']:.3f}"
    s = row.get("score", {})
    return (
        f"m={row['m']} n_sigma={row['n_sigma']} nodes={row['n_nodes']} det={row['det_n']} wall={row['wall_s']:.1f}s "
        f"dI={change.get('i_rel_l2', float('nan')):.2e} dV={change.get('v_usage', float('nan')):.3f} "
        f"I_ref={s.get('i_rel_l2_ref', float('nan')):.2e} V_use={s.get('v_pixel_usage', float('nan')):.3f}"
    )


def _run_ckpt(
    ckpt: common.Checkpoint,
    case: Case,
    config: JobConfig,
    reference: rf.ReferenceMaps | None,
    base: Maps | None,
    tag: str = "",
) -> dict[str, Any]:
    """A protocol row, from the checkpoint when it is there; ``change`` is against the base."""
    key = _key(case.scene, case.label, config, tag)
    found = ckpt.get(key)
    if found is not None:
        return found
    try:
        run = run_case(case, config, reference, keep_maps=base is not None)
    except GridRuleViolation as ex:
        return ckpt.put(key, {"config": config.key(), "refused": str(ex)})
    row = run.row
    if base is not None:
        row["change"] = change_from(run.maps, base)
    print(f"  {case.label} {tag}: {_row_line(row)}", flush=True)
    return ckpt.put(key, row)


def _base_run(ckpt: common.Checkpoint, name: str, case: Case, config: JobConfig, reference) -> tuple[dict, Maps]:
    key = _key(case.scene, case.label, config, "base")
    path = map_dir(name) / f"{common.param_hash(key)}.npz"
    found = ckpt.get(key)
    if found is not None and path.is_file():
        return found, Maps.load(path)
    run = run_case(case, config, reference, keep_maps=True)
    run.maps.save(path)
    print(f"  {case.label} base: {_row_line(run.row)}", flush=True)
    return ckpt.put(key, run.row), run.maps


def final_config(scene: Scene, chosen: dict[str, Any]) -> JobConfig:
    """The final combination: lowest passing grids and N_env, the rule's M and δσ, the verified fast path."""
    broad = scene.source.fwhm_um > 0.0
    n_env = chosen.get("n_env") if broad else None
    return JobConfig(
        field_n=chosen.get("field_n", max(512, scene.field_n)),
        det_n=chosen.get("det_n", max(1024, scene.detector.n_px)),
        levels=_levels(scene) if n_env is not None else BRUTE_LEVELS,
        n_env=n_env,
        surface_model="straight",
        allow_tilt_violation=not scene.replay_runnable,
        l3_rule=n_env is not None and any(p.kind in ("lens_zmx", "plate") for p in scene.parts),
    )


def protocol_case(name: str, case: Case, ckpt: common.Checkpoint) -> dict[str, Any]:
    """The one-factor search of one case (module docstring): its table, final row and margins."""
    scene = case.scene
    print(f"[{name} case {case.index}: {case.label}]", flush=True)
    reference = reference_maps(scene)
    rule_m, rule_info = rule_of(scene)
    if common.quick():
        config = quick_config(scene)
        row = _run_ckpt(ckpt, case, config, reference, None, tag="quick")
        return {
            "label": case.label,
            "scan": scene.scan,
            "rule": rule_info,
            "final": config.key(),
            "final_row": row,
            "table": [],
        }
    base = base_config(scene, rule_m)
    base_row, base_maps = _base_run(ckpt, name, case, base, reference)
    table: list[dict[str, Any]] = []
    chosen: dict[str, Any] = {}
    skipped: list[dict[str, str]] = []

    def walk(factor: str, make: Callable[[Any], JobConfig | None]) -> None:
        for value in LADDERS[factor]:
            config = make(value)
            if config is None:
                continue
            if config == base:
                skipped.append(
                    {"row": f"{factor} = {value:g}", "reason": "기준점과 같은 설정이라 자기 자신과 비교한다"}
                )
                continue
            row = _run_ckpt(ckpt, case, config, reference, base_maps, tag=f"{factor}={value}")
            table.append({"factor": factor, "value": value, **row})
            if "refused" in row or not passes_quarter(row["change"]):
                break
            chosen[factor] = value

    walk("field_n", lambda v: replace(base, field_n=v) if v < base.field_n else None)
    for n in LADDERS["det_n"]:
        if n >= base_maps.n:
            continue
        row = detector_row(base_maps, n)
        table.append({"factor": "det_n", "value": n, **row})
        print(f"  {case.label} det_n={n}: {_row_line(row)}", flush=True)
        if not passes_quarter(row["change"]):
            break
        chosen["det_n"] = n
    controls = det_controls(base_maps, rule_info)
    if scene.source.fwhm_um > 0.0:
        levels = _levels(scene)
        walk("n_env", lambda v: replace(base, levels=levels, n_env=v))
        walk("delta_sigma_div", lambda v: replace(base, delta_sigma_div=v))
    if max(scene.source.emitter_mm or (0.0, 0.0)) > 0.0:
        walk("m_scale", lambda v: replace(base, m=(max(1, round(rule_m[0] * v)), max(1, round(rule_m[1] * v)))))

    final = final_config(scene, chosen)
    # Only what is scored changed for demodulated scenes (v_demod_*), so only their final row runs again.
    tag = "final-demod3" if "demod" in scene.v_kind else "final"
    final_row = _run_ckpt(ckpt, case, final, reference, base_maps, tag=tag)
    return {
        "label": case.label,
        "scan": scene.scan,
        "rule": rule_info,
        "base": base.key(),
        "base_row": base_row,
        "chosen": chosen,
        "final": final.key(),
        "final_row": final_row,
        "table": table,
        "det_controls": controls,
        "not_applicable_rows": skipped,
    }


def config_from(d: dict[str, Any]) -> JobConfig:
    return JobConfig(
        field_n=d["field_n"],
        det_n=d["det_n"],
        levels=frozenset(d["levels"]),
        delta_sigma_div=d["delta_sigma_div"],
        n_sigma=d["n_sigma"],
        n_env=d["n_env"],
        m=None if d["m"] is None else tuple(d["m"]),
        surface_model=d["surface_model"],
        promote=d["promote"],
        order=d["order"],
        defect=d["defect"],
        allow_tilt_violation=d["allow_tilt_violation"],
        lut_per_fwhm=d["lut_per_fwhm"],
        l3_rule=d.get("l3_rule", False),
        l5_j_scale=d.get("l5_j_scale", 1.0),
    )


# --- scans: the §6 quantities a single frame cannot give ------------------------------------------------------------


def _v_of(scene: Scene, config: JobConfig) -> float:
    maps = Maps.of(run_scene(scene, config))
    return mt.v_mutual(maps.mutual, maps.ia, maps.ib)


def _peak_of(x: np.ndarray, y: np.ndarray) -> float:
    """Parabola through the largest sample and its neighbours."""
    k = int(np.argmax(y))
    if k == 0 or k == y.size - 1:
        return float(x[k])
    a, b, c = y[k - 1], y[k], y[k + 1]
    return float(x[k] + 0.5 * (a - c) / (a - 2.0 * b + c) * (x[1] - x[0]))


def scan_config(scene: Scene) -> JobConfig:
    """Fringe-free frames on small grids: what a scan point needs (the grids are checked by the frames themselves)."""
    return JobConfig(field_n=128, det_n=128, levels=_levels(scene), n_env=3, surface_model="straight", l3_rule=True)


def four_step_frames(d_um: float, delta_um: float, offset: float) -> list[Scene]:
    """Four S-TS frames, each a further λ/4 of OPD (Δ_t moves λ/8, the arm phase π/2). ``offset`` shifts the first frame
    in steps of λ/4: −1.5 centres them on the frame's own OPD, so the coherence envelope's slope cancels, and 0 is the
    off-centre set, whose frames sit up one side of it and bias V."""
    step_mm = 0.53 / 8.0 * 1e-3
    return [bs.s_ts(d_um, delta_t_for_opd_mm(delta_um, d_um) + step_mm * (k + offset)) for k in range(4)]


def _four_step_v(area_intensities: list[float]) -> float:
    return float(mt.four_step(*area_intensities).v)


def _dense_area(scene: Scene) -> float:
    return float(np.sum(rf.UnfoldedScene(scene).pixel_maps(REF_N).intensity))


def four_step_row(d_um: float, delta_um: float, config: JobConfig) -> dict[str, Any]:
    """§6.2's cross-check of ``mutual``: 4-step on area-integrated frames, job and dense integrals, centred and off
    centre. The centred reading gates; the off-centre one is the planted control, the same estimator on frames that do
    not straddle the OPD."""
    base = Maps.of(run_scene(bs.s_ts(d_um, delta_t_for_opd_mm(delta_um, d_um)), config))
    value = mt.v_mutual(base.mutual, base.ia, base.ib)
    tolerance = 0.02 * max(value, 0.2)
    out: dict[str, Any] = {"kind": "s_ts_four_step", "d_um": d_um, "opd_um": delta_um, "v_mutual": value}
    for label, offset in (("", -1.5), ("_off_centre", 0.0)):
        frames = four_step_frames(d_um, delta_um, offset)
        job = _four_step_v([float(np.sum(Maps.of(run_scene(f, config)).intensity)) for f in frames])
        dense = _four_step_v([_dense_area(f) for f in frames])
        out[f"v_four_step{label}"] = job
        out[f"v_four_step_dense{label}"] = dense
        out[f"v_dev{label}"] = abs(job - value) / tolerance
    return out


def scans_of(name: str, ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """Plan AC-33: 41-point OPD scan and far frames. AC-35: Δ_peak, W, V_peak. S-TS: 4-step against ``mutual``."""
    rows: list[dict[str, Any]] = []
    points = 11 if common.quick() else 41
    if name == "S-T":
        closed = rf.closed_form_fwhm(0.53, 0.03)
        offsets = np.linspace(-1.0, 1.0, points) * closed  # the M1 offset; OPD is twice this
        config = scan_config(bs.s_t())
        key = {"rev": REV, "scan": "S-T", "config": config.key(), "points": points}

        def run() -> dict[str, Any]:
            values = np.array([_v_of(bs.s_t(0.0, float(x)), config) for x in offsets])
            width = mt.fwhm(2.0 * offsets, values)
            reference = rf.coherence_fwhm(0.53, 0.03)
            far = {m: _v_of(bs.s_t(0.0, 0.5 * m * closed), config) for m in (5, 10, 50, 100)}
            return {
                "kind": "s_t_envelope",
                "fwhm_um": width,
                "fwhm_ref_um": reference,
                "fwhm_dev": abs(width - reference) / reference,
                "far_v": far,
                "far_v_max": max(far.values()),
                "opd_um": (2.0 * offsets).tolist(),
                "v": values.tolist(),
            }

        rows.append(ckpt.get(key) or ckpt.put(key, run()))
    if name == "S-D":
        for length in (1.0, 2.0, 5.0, 10.0):
            reference = rf.dispersion_reference(length, 0.53, 0.03)
            config = scan_config(bs.s_d(length))
            key = {"rev": REV, "scan": "S-D", "L": length, "config": config.key(), "points": points}

            def run(length: float = length, reference=reference, config=config) -> dict[str, Any]:
                half = 1.5 * reference.width_um
                offsets = np.linspace(-half, half, points)
                values = np.array([_v_of(bs.s_d(length, opd_offset_um=float(x)), config) for x in offsets])
                top = _peak_of(offsets, values)
                peak = (bs.NG_BK7_530 - 1.0) * length * 1e3 + top
                width = mt.fwhm(offsets, values)
                return {
                    "kind": "s_d_envelope",
                    "L_mm": length,
                    "delta_peak_um": peak,
                    "delta_peak_ref_um": reference.delta_peak_um,
                    "peak_abs_um": abs(peak - reference.delta_peak_um),
                    "width_um": width,
                    "width_ref_um": reference.width_um,
                    "width_dev": abs(width - reference.width_um) / reference.width_um,
                    "v_peak": float(values.max()),
                    "v_peak_ref": reference.v_peak,
                    "v_peak_dev": abs(float(values.max()) - reference.v_peak) / reference.v_peak,
                    "opd_offset_um": offsets.tolist(),
                    "v": values.tolist(),
                }

            rows.append(ckpt.get(key) or ckpt.put(key, run()))
    if name == "S-TS":
        for d_um, delta_um in ((133.0, 4.0), (400.0, 4.0)):
            config = replace(scan_config(bs.s_ts(d_um)), field_n=256, det_n=256)
            key = {
                "rev": REV,
                "scan": "S-TS-4step",
                "frames": "centred",
                "d": d_um,
                "opd": delta_um,
                "config": config.key(),
            }

            def run(d_um: float = d_um, delta_um: float = delta_um, config=config) -> dict[str, Any]:
                return four_step_row(d_um, delta_um, config)

            rows.append(ckpt.get(key) or ckpt.put(key, run()))
    if name == "S-L-B":
        # AC-36's envelope: the trombone scans the OPD. FWHM against brute force (N_σ all built) at the same grids, with
        # the plate of the same glass (F40) beside them as a cross-check that does not gate.
        scene = bs.s_l_b()
        glass = rf.dispersion_reference(2.0 * lens_values(scene.rule).thickness_mm, 0.53, 0.03)
        half = 1.5 * glass.width_um
        offsets = np.linspace(-half, half, points)
        grids = {"field_n": 128 if common.quick() else 256, "det_n": 128, "surface_model": "straight"}
        for title, config in (
            ("규칙", JobConfig(levels=LEVELS_POINT, n_env=1, l3_rule=True, **grids)),
            ("브루트포스", JobConfig(levels=BRUTE_LEVELS, **grids)),
        ):
            key = {"rev": REV, "scan": "S-L-B", "title": title, "config": config.key(), "points": points}

            def run(config=config, title=title) -> dict[str, Any]:
                values = np.array([_v_of(bs.s_l_b(2.933 + float(x) * 5e-4), config) for x in offsets])
                return {
                    "kind": "s_l_b_envelope",
                    "title": title,
                    "fwhm_um": mt.fwhm(offsets, values),
                    "peak_offset_um": _peak_of(offsets, values),
                    "v_peak": float(values.max()),
                    "plate_fwhm_um": glass.width_um,
                    "plate_v_peak": glass.v_peak,
                    "opd_offset_um": offsets.tolist(),
                    "v": values.tolist(),
                }

            rows.append(ckpt.get(key) or ckpt.put(key, run()))
    if name in ("S-S", "S-TS"):
        # Plan line 415: the second emitter axis, once. 31 × 31 against 31 × the rule's M on the common small grid.
        scene = bs.s_s(bs.d_for_u_um(1.5, 0.2)) if name == "S-S" else bs.s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0))
        config = JobConfig(field_n=256, det_n=256, levels=BRUTE_LEVELS, m=(31, 5), surface_model="straight")
        key = {"rev": REV, "scan": "cross_2d", "scene": name, "config": config.key()}

        def cross() -> dict[str, Any]:
            base = Maps.of(run_scene(scene, replace(config, m=(31, 31))))
            change = change_from(Maps.of(run_scene(scene, config)), base)
            return {"kind": "cross_2d", "scan": scene.scan, "m": [31, 5], "m_cross": [31, 31], **change}

        rows.append(ckpt.get(key) or ckpt.put(key, cross()))
    return rows


# --- negative controls ----------------------------------------------------------------------------------------------


def _at_opd(maps: Maps, scene: Scene, opd_um: float) -> tuple[float, float]:
    """``(V, |γ|)`` at the brightest pixel of that OPD: ``V = |γ|·2√(I_a I_b)/(I_a + I_b)``, and away from the beams'
    centres the second factor is far from 1 on a tilted arm (0.49 at 49 µm in the 66 ± 24 frame)."""
    model = rf.UnfoldedScene(scene)
    points, _ = model.detector_points(maps.n)
    miss = np.abs(model.opd_um(points) - opd_um)
    near = miss <= float(miss.min()) + 1e-6
    index = np.unravel_index(int(np.argmax(np.where(near, maps.ia + maps.ib, -1.0))), miss.shape)
    gamma = abs(complex(maps.mutual[index])) / math.sqrt(float(maps.ia[index] * maps.ib[index]))
    return float(maps.v_map[index]), gamma


def _caught_by_reference(scene: Scene, config: JobConfig) -> tuple[bool, str]:
    s = score(run_scene(scene, config), scene, reference_maps(scene))
    caught = s["v_pixel_usage"] > 1.0 or s["v_pixel_usage_dim"] > 1.0 or s["i_rel_l2_ref"] > LIMIT_I
    usage = f"V 사용률 {s['v_pixel_usage']:.2f}, 문턱 1e-3에서 {s['v_pixel_usage_dim']:.2f}"
    return caught, f"{usage}, 세기 rel L2 {s['i_rel_l2_ref']:.2e}"


def negative_controls(name: str) -> list[tuple[str, str, Callable[[], tuple[bool, str]]]]:
    """The planted defects of plan §6 per scene: ``(name, expected, control)``, control returning (caught, observed)."""
    straight = {"surface_model": "straight"}
    out: list[tuple[str, str, Callable[[], tuple[bool, str]]]] = []

    def fixed_n(n: int, opd_um: float, defect: str | None = None) -> Callable[[], tuple[bool, str]]:
        def control() -> tuple[bool, str]:
            scene = bs.s_t(2.0, 33.0)
            config = JobConfig(field_n=128, det_n=512, levels=BRUTE_LEVELS, n_sigma=n, defect=defect, **straight)
            v, gamma = _at_opd(Maps.of(run_scene(scene, config)), scene, opd_um)
            return gamma >= 0.9, f"N = {n}, OPD {opd_um} µm: |γ| = {gamma:.3f} (V = {v:.3f}, 어두운 픽셀), 참값 0"

        return control

    def bright_alias() -> tuple[bool, str]:
        scene = bs.s_t(2.0, 23.9)  # the frame's centre at 49 µm, so the alias lands on the lit pixels
        result = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE_LEVELS, n_sigma=21, **straight))
        v, _ = _at_opd(Maps.of(result), scene, 49.0)
        good = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE_LEVELS, **straight))
        v_rule = _at_opd(Maps.of(good), scene, 49.0)[0]
        return v >= 0.9, f"N = 21, 프레임 중심 49 µm: V = {v:.3f}; 규칙 N = {good.n_sigma}: V = {v_rule:.3f}"

    def demod_alias() -> tuple[bool, str]:
        scene = bs.s_t(2.0, 6.0)
        reference = reference_maps(scene)
        grid = JobConfig(field_n=128, det_n=512, levels=BRUTE_LEVELS, **straight)
        planted = score(run_scene(scene, replace(grid, n_sigma=14)), scene, reference)["v_demod_wide_usage"]
        rule = score(run_scene(scene, grid), scene, reference)["v_demod_wide_usage"]
        return (
            planted > 1.0 and rule <= 1.0,
            f"폭 {DEMOD_GATE_WIDTH}f 절대값: N = 14 사용률 {planted:.2f}, 규칙 N {rule:.2f}",
        )

    if name == "S-T":
        out.append(("고정 N = 21", "49 µm에서 |γ| ≥ 0.9 (F17a)", fixed_n(21, 49.0)))
        out.append(("고정 N = 21, 중심 49 µm", "밝은 픽셀에서 V ≥ 0.9 (F17a)", bright_alias))
        out.append(("고정 N = 35, 창 끔", "83.3 µm에서 |γ| ≥ 0.9 (F17a)", fixed_n(35, 83.3, "no_window")))
        out.append(("고정 N = 14, 복조 V 폭 0.4f", "절대 판정이 잡고 규칙 N은 통과한다", demod_alias))
        centre = JobConfig(field_n=128, det_n=512, levels=BRUTE_LEVELS, defect="d_max_center", **straight)
        out.append(
            (
                "프레임 중심 D_max",
                "픽셀별 비교가 잡는다 (F33). 세기 ≥ 10 %만 보면 놓치고 1e-3까지 내려야 잡는다",
                lambda: _caught_by_reference(bs.s_t(2.0, 6.0), centre),
            )
        )
    if name == "S-S":

        def fixed_m() -> tuple[bool, str]:
            result = run_scene(bs.s_s(bs.d_for_u_um(5.0, 0.2)), JobConfig(field_n=128, det_n=128, m=(5, 3), **straight))
            maps = Maps.of(result)
            v = mt.v_mutual(maps.mutual, maps.ia, maps.ib)
            return v >= 0.8, f"u = M = 5: V = {v:.3f}, 참값 0"

        far = bs.s_s(bs.d_for_u_um(5.5, 1.0), far=True)
        m3 = JobConfig(field_n=512, det_n=256, m=(3, 3), **straight)
        still = JobConfig(field_n=512, det_n=256, m=(43, 15), defect="no_beam_shift", **straight)
        out.append(("고정 M, u = M", "V ≈ 1 (plan 666)", fixed_m))
        out.append(("M = 3", "픽셀 V 또는 세기에서 탈락", lambda: _caught_by_reference(far, m3)))
        out.append(("빔 이동 끔", "픽셀 V 또는 세기에서 탈락 (F41)", lambda: _caught_by_reference(far, still)))

        def l5_sign() -> tuple[bool, str]:
            scene = bs.s_s(bs.d_for_u_um(1.5, 0.2) + bs.LED_UM / 4.0)
            grid = JobConfig(field_n=128, det_n=128, **straight)
            brute = Maps.of(run_scene(scene, grid))
            with_l5 = replace(grid, levels=BRUTE_LEVELS | {"L5"})
            right = change_from(Maps.of(run_scene(scene, with_l5)), brute)["i_rel_l2"]
            wrong = change_from(Maps.of(run_scene(scene, replace(with_l5, l5_j_scale=-1.0))), brute)["i_rel_l2"]
            return (
                wrong > LIMIT_I and right <= LIMIT_I,
                f"u = 1.5, d + λ/4: |I| rel L2 J×−1 {wrong:.2e}, J×1 {right:.2e}",
            )

        out.append(("L5 J×−1, d + λ/4", "브루트포스 대비 세기가 J의 부호를 잡는다 (정수 λ 프레임은 못 본다)", l5_sign))
    if name == "S-TS":
        shear = bs.s_ts(3000.0, delta_t_for_opd_mm(0.0, 3000.0))
        raw = JobConfig(field_n=128, det_n=128, levels=LEVELS_POINT, m=(61, 3), n_env=1, **straight)
        out.append(("L1 그대로 (τ 없음)", "plan 281: 큰 전단에서 깨진다", lambda: _caught_by_reference(shear, raw)))
    if name == "S-D":

        def cap(offset_um: float, *, window: bool) -> Callable[[], tuple[bool, str]]:
            """F17, F32 at L = 10: the cap ``spread + 6Δ`` instead of ``2·spread + 6Δ``, against the dense FT. With the
            window on the rule's N must pass; with it off its N has an alias of its own, so only the planted run is
            judged and both are shown. −213 µm lies outside the ±150.2 µm window, where ``mutual`` is 0 at any N."""

            def control() -> tuple[bool, str]:
                scene = bs.s_d(10.0, opd_offset_um=offset_um)
                reference = reference_maps(scene)
                grids = {"field_n": 128, "det_n": 128, "levels": BRUTE_LEVELS, **straight}
                extra = "" if window else "+no_window"
                rule = run_scene(scene, JobConfig(defect="no_window" if not window else None, **grids))
                planted = run_scene(scene, JobConfig(defect="d_max_spread_cap" + extra, **grids))
                s_rule, s_planted = score(rule, scene, reference), score(planted, scene, reference)
                caught = s_planted["v_pixel_usage"] > 1.0 and (not window or s_rule["v_pixel_usage"] <= 1.0)
                v_rule, v_planted = s_rule["v_pixel_lit_max"], s_planted["v_pixel_lit_max"]
                text = (
                    f"규칙 N = {rule.n_sigma}: V {v_rule:.2e}, 사용률 {s_rule['v_pixel_usage']:.2f}; "
                    f"상한 N = {planted.n_sigma}: V {v_planted:.2e}, 사용률 {s_planted['v_pixel_usage']:.2f}"
                )
                return caught, text

            return control

        out.append(
            ("D_max 상한 spread + 6Δ, −145 µm", "창 안에서 픽셀 V가 잡는다 (F17, F32)", cap(-145.0, window=True))
        )
        out.append(
            ("D_max 상한 spread + 6Δ, −213 µm, 창 끔", "plan 698의 프레임, 픽셀 V가 잡는다", cap(-213.0, window=False))
        )
    if name in ("S-L", "S-ML", "S-L-AL", "S-L-B"):

        def thin_lens() -> tuple[bool, str]:
            """Against the base point, on the final grid where there is one: the reading does not depend on it (S-L
            1.38e-2 on both, S-L-B 1.01e-2 and 1.00e-2), and S-L-B's base grid takes 23× as long. V alone cannot see
            this defect on S-L (0.82 % against ±2 %)."""
            case = scene_cases(name)[0]
            base = base_config(case.scene, rule_of(case.scene)[0])
            ckpt = common.checkpoint(exp_name(name))
            _, base_maps = _base_run(ckpt, name, case, base, reference_maps(case.scene))
            entry = next((c for c in load_detail(name)["cases"] if c["label"] == case.label and c.get("final")), None)
            grid = base if entry is None else config_from(entry["final"])
            thin = replace(grid, levels=BRUTE_LEVELS, n_env=None, l3_rule=False, surface_model="thin")
            maps = Maps.of(run_scene(case.scene, thin))
            moved = change_from(maps, base_maps)["i_rel_l2"]
            v = mt.v_mutual(maps.mutual, maps.ia, maps.ib)
            target = case.scene.targets.get("v_ray", mt.v_mutual(base_maps.mutual, base_maps.ia, base_maps.ib))
            dev = abs(v - target) / target
            return (
                moved > LIMIT_I or dev > 0.02,
                f"기준점 대비 세기 rel L2 {moved:.2e}, V = {v:.4f} (기준 {target:.4f}, {dev:.2%})",
            )

        out.append(("렌즈 팔에 얇은 렌즈 모델, 세기와 V", f"세기 rel L2 > {LIMIT_I:g} 또는 V 2 % 초과", thin_lens))
    if name == "S-L-B":

        def alias() -> tuple[bool, str]:
            config = JobConfig(n_sigma=12, levels=BRUTE_LEVELS, defect="no_window", surface_model="straight")
            result = run_scene(bs.s_l_b(delta_t_mm=0.0), config)
            maps = Maps.of(result)
            v = float(np.max(maps.v_map[(maps.ia + maps.ib) >= 0.1 * float((maps.ia + maps.ib).max())]))
            return v >= 0.2, f"군 OPD 5.866 mm, N = 12, 창 끔: 픽셀 V 최대 {v:.3f}, 참값 0"

        out.append(("고정 N, 창 끔, 군 OPD 미상쇄", "가짜 V (F40: 참값 0)", alias))

        def few_nodes() -> tuple[bool, str]:
            """L3 with the node test off (F26). The error does not fall monotonically with N_env when û holds chromatic
            phase: hats blend û across more than a radian. N_env = 2 is the bad count; N_env = 1 happens to pass at the
            10 % gate, so it is a note and not this control."""
            scene = scene_cases(name)[0].scene
            grid = {"field_n": 128, "det_n": 128, **straight}
            brute = Maps.of(run_scene(scene, JobConfig(levels=BRUTE_LEVELS, **grid)))
            two, one = (
                change_from(Maps.of(run_scene(scene, JobConfig(levels=LEVELS_POINT, n_env=n, **grid))), brute)
                for n in (2, 1)
            )
            text = (
                f"N_env = 2: V 사용률 {two['v_usage']:.2f}, 세기 {two['i_rel_l2']:.2e}. "
                f"참고, N_env = 1: V 사용률 {one['v_usage']:.3f}, 세기 {one['i_rel_l2']:.2e} "
                "(오차가 N_env에 단조롭지 않다)"
            )
            return two["v_usage"] > 1.0 or two["i_rel_l2"] > LIMIT_I, text

        out.append(("L3, N_env = 2 (렌즈 팔, 규칙 끔, F26)", "브루트포스 대비 V 또는 세기에서 탈락", few_nodes))
    return out


def run_negatives(name: str) -> list[dict[str, Any]]:
    ckpt = common.checkpoint(exp_name(name))
    rows = []
    for title, expected, control in negative_controls(name):
        key = {"rev": rev_of(name), "negative": title, "scene": name}
        found = ckpt.get(key)
        if found is None:
            caught, observed = control()
            found = ckpt.put(key, {"name": title, "expected": expected, "observed": observed, "ok": bool(caught)})
        rows.append(found)
        print(f"  negative: {found}", flush=True)
    return rows


# --- results --------------------------------------------------------------------------------------------------------


def criteria_of(detail: dict[str, Any]) -> list[common.Criterion]:
    """The limits of the module docstring, worst value per kind over the cases and scans."""
    cases = detail["cases"]

    def worst(key: str) -> tuple[float, str] | None:
        values = [
            (c["final_row"]["score"][key], c["label"])
            for c in cases
            if key in c["final_row"].get("score", {}) and key not in c.get("not_applicable", {})
        ]
        return max(values, key=lambda v: v[0]) if values else None

    out: list[common.Criterion] = []
    for key, limit, title in (
        ("v_pixel_usage", 1.0, "픽셀 V 허용치 사용률 (세기 ≥ 10 %)"),
        ("v_area_usage", 1.0, "면적 V 허용치 사용률"),
        ("i_rel_l2_ref", LIMIT_I, "세기 rel L2 (조밀 기준)"),
        ("v_mutual_dev", 0.02, "mutual V 편차 (광선 기준)"),
        ("fringe_period_dev", 0.01, "무늬 간격 편차"),
        ("v_demod_usage", 1.0, "복조 V 사용률 (작업 vs 기준, 같은 추정기)"),
        ("v_demod_wide_usage", 1.0, f"복조 V 사용률 (폭 {DEMOD_GATE_WIDTH}f, 배경 제거, 조밀 기준 절대값)"),
    ):
        found = worst(key)
        if found is not None:
            out.append(common.Criterion(title, found[0], limit, "<=", case=found[1]))
    changes = [
        (c["final_row"]["change"]["i_rel_l2"], c["label"])
        for c in cases
        if c["final_row"].get("change") and "final_vs_base" not in c.get("not_applicable", {})
    ]
    if changes:
        value, label = max(changes)
        out.append(common.Criterion("최종 vs 기준점 |I| rel L2", value, LIMIT_I, "<=", case=label))
    if detail["brute"]:
        value, label = max((row["i_rel_l2"], row["label"]) for row in detail["brute"])
        out.append(common.Criterion("최종 vs 브루트포스 |I| rel L2", value, LIMIT_I, "<=", case=label))
    for row in detail["scans"]:
        kind = row["kind"]
        if kind == "s_t_envelope":
            out.append(common.Criterion("포락선 FWHM 편차", row["fwhm_dev"], 0.02, "<="))
            out.append(common.Criterion("원거리 V", row["far_v_max"], 0.02, "<="))
        elif kind == "s_d_envelope":
            case = f"L={row['L_mm']:g}"
            out.append(
                common.Criterion("봉우리 절대 오차", row["peak_abs_um"], PEAK_ABS_UM, "<=", case=case, unit="µm")
            )
            out.append(common.Criterion("포락선 폭 편차", row["width_dev"], 0.02, "<=", case=case))
            out.append(common.Criterion("V_peak 편차", row["v_peak_dev"], 0.02, "<=", case=case))
        elif kind == "s_ts_four_step":
            out.append(common.Criterion("4-step V 사용률", row["v_dev"], 1.0, "<=", case=f"d={row['d_um']:g}"))
        elif kind == "cross_2d":
            out.append(common.Criterion("2축 교차 |I| rel L2", row["i_rel_l2"], LIMIT_I / 4.0, "<="))
            out.append(common.Criterion("2축 교차 V 사용률", row["v_usage"], 0.25, "<="))
    for label, entry in detail["l5"].items():
        if "refused" in entry:
            continue
        out.append(common.Criterion("L5 vs 브루트포스 |I| rel L2", entry["i_rel_l2"], LIMIT_I, "<=", case=label))
        out.append(common.Criterion("L5 vs 브루트포스 V 사용률", entry["v_usage"], 1.0, "<=", case=label))
        if "v_pixel_usage" in entry["l5_row"]["score"]:
            usage = entry["l5_row"]["score"]["v_pixel_usage"]
            out.append(common.Criterion("L5 픽셀 V 사용률 (조밀 기준)", usage, 1.0, "<=", case=label))
    envelopes = {row["title"]: row for row in detail["scans"] if row["kind"] == "s_l_b_envelope"}
    if len(envelopes) == 2:
        brute = envelopes["브루트포스"]["fwhm_um"]
        value = abs(envelopes["규칙"]["fwhm_um"] - brute) / brute
        out.append(common.Criterion("포락선 FWHM 편차 (브루트포스 기준)", value, 0.02, "<="))
    return out


def proposals_of(name: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in cases:
        final, row = c.get("final") or {}, c.get("final_row") or {}
        prefix = f"ac38.{name}.{c['label']}"
        out[f"{prefix}.field_n"] = final.get("field_n")
        out[f"{prefix}.det_n"] = row.get("det_n", final.get("det_n"))
        out[f"{prefix}.n_env"] = row.get("n_nodes")
        out[f"{prefix}.n_sigma"] = row.get("n_sigma")
        out[f"{prefix}.m"] = row.get("m")
        out[f"{prefix}.levels"] = final.get("levels")
    return out


def load_detail(name: str) -> dict[str, Any]:
    empty = {"cases": [], "negatives": [], "scans": [], "brute": [], "direct": [], "l5": {}}
    path = common.results_dir() / f"{exp_name(name)}.detail.json"
    if not path.is_file():
        return empty
    with path.open(encoding="utf-8") as stream:
        return {**empty, **json.load(stream)}


def _recovery(detail: dict[str, Any]) -> list[str]:
    """Plan row E2's listed recovery actions in the final combinations."""
    levels = {level for c in detail["cases"] for level in (c.get("final") or {}).get("levels", ())}
    return [text for key, text in (("L1p", "L1′ 적용"), ("L5", "L5 적용, 브루트포스 대비 측정 후")) if key in levels]


def _commit_of_row(ckpt: common.Checkpoint, row: dict[str, Any] | None) -> str | None:
    """The commit that wrote this job's row, from its checkpoint entry: a result's ``env`` stamps HEAD at the time of
    the write, over rows older than that. A job's ``seconds`` are its fingerprint; an adopted L5's final row is its
    measurement's ``l5_row``."""
    if not row or "seconds" not in row:
        return None
    found = [
        entry["commit"]
        for entry in ckpt._entries.values()
        if isinstance(entry["value"], dict)
        and row["seconds"] in (entry["value"].get("seconds"), entry["value"].get("l5_row", {}).get("seconds"))
    ]
    return found[-1] if found else None


def _stamp_final_commits(detail: dict[str, Any], ckpt: common.Checkpoint) -> None:
    """A final whose row is not in this worktree's checkpoints keeps the commit it has."""
    for c in detail["cases"]:
        commit = _commit_of_row(ckpt, c.get("final_row"))
        if commit is not None:
            c["final_commit"] = commit


def stamp_final(name: str) -> None:
    """``final_commit`` on a result written before it existed: no job, and only the detail changes. From the worktree
    that ran the scene, or with ``OPTRAY_BENCH_CKPT_DIR`` on its checkpoint folder."""
    exp = exp_name(name)
    detail = load_detail(name)
    _stamp_final_commits(detail, common.checkpoint(exp))
    common.write_detail(exp, detail)
    for c in detail["cases"]:
        print(f"  {c['label']}: {c.get('final_commit')}", flush=True)


def write_scene_result(name: str, detail: dict[str, Any]) -> None:
    exp = exp_name(name)
    scenes = {c.label: c.scene for c in scene_cases(name)}
    for c in detail["cases"]:
        c["not_applicable"] = frame_not_applicable(c, scenes[c["label"]])
    _stamp_final_commits(detail, common.checkpoint(exp))
    common.write_detail(exp, detail)
    cases = detail["cases"]
    prior = common.read_result(exp) or {}
    summary = [
        {
            "label": c["label"],
            "final": c.get("final"),
            "chosen": c.get("chosen"),
            "n_nodes": c.get("final_row", {}).get("n_nodes"),
            "n_sigma": c.get("final_row", {}).get("n_sigma"),
            "m": c.get("final_row", {}).get("m"),
            "wall_s": c.get("final_row", {}).get("wall_s"),
            "score": c.get("final_row", {}).get("score"),
            "change": c.get("final_row", {}).get("change"),
            "seconds": c.get("final_row", {}).get("seconds"),
            "not_applicable": c["not_applicable"],
        }
        for c in cases
    ]
    times = [c["final_row"]["wall_s"] for c in cases if "wall_s" in c.get("final_row", {})]
    timing = prior.get("timing")
    if timing is None or bool(timing.get("official")) != common.official():
        timing = {"official": False, "samples_ms": [1e3 * t for t in times], "note": "단일 스레드"}
    common.write_result(
        exp,
        "미완료",
        f"{name}: 프레임 {len(cases)}개, 음성 대조 {len(detail['negatives'])}개. 시간은 잠정, 판정은 공식 측정 뒤",
        criteria_of(detail),
        recovery=_recovery(detail),
        proposals=proposals_of(name, cases),
        negative_controls=[
            *detail["negatives"],
            *_l5_negatives(detail),
            *_scan_negatives(detail),
            *_det_negatives(detail),
        ],
        checked_range={"cases": [c["label"] for c in cases], "l5_cases": sorted(detail["l5"])},
        timing=timing,
        params={"cases": summary, "rev": REV},
        notes_ko=[
            "시간은 lead drain 전까지 잠정(단일 스레드).",
            "기준점과 최종 조합은 펼친 거울 경로(accel.straight_path, 계획 표에 없는 속도 조치)를 쓴다. "
            "--brute가 surface_op.ray 대비를 닫는다.",
            *_det_not_applicable(detail),
            *_rows_not_applicable(detail),
            *_demod_note(detail),
        ],
    )


def run_accuracy(name: str, only: int | None) -> None:
    ckpt = common.checkpoint(exp_name(name))
    selected = [c for c in scene_cases(name) if only is None or c.index == only]
    with common.cpu_slots(1):
        new = [protocol_case(name, c, ckpt) for c in selected]
    detail = load_detail(name)
    kept = {c["label"]: c for c in detail["cases"]}
    for entry in new:
        if kept.get(entry["label"], {}).get("chosen", {}).get("l5"):
            _take_l5(entry, detail["l5"].get(entry["label"]))
    kept.update({c["label"]: c for c in new})
    detail["cases"] = [kept[c.label] for c in scene_cases(name) if c.label in kept]
    write_scene_result(name, detail)


def run_negative_controls(name: str) -> None:
    with common.cpu_slots(1):
        rows = run_negatives(name)
    detail = load_detail(name)
    detail["negatives"] = rows
    write_scene_result(name, detail)


def run_scans(name: str) -> None:
    with common.cpu_slots(1):
        rows = scans_of(name, common.checkpoint(exp_name(name)))
    detail = load_detail(name)
    detail["scans"] = rows
    write_scene_result(name, detail)


def run_brute(name: str, only: int | None) -> None:
    """L0 on ``surface_op.ray`` at each case's final grid: plan line 276's brute force, against the final
    combination."""
    detail = load_detail(name)
    ckpt = common.checkpoint(exp_name(name))
    rows = {r["label"]: r for r in detail["brute"]}
    cases = {c.label: c for c in scene_cases(name) if only is None or c.index == only}
    with common.cpu_slots(1):
        for entry in detail["cases"]:
            case = cases.get(entry["label"])
            if case is None or "final" not in entry:
                continue
            final = config_from(entry["final"])
            brute = replace(final, levels=BRUTE_LEVELS, n_env=None, surface_model="ray")
            key = _key(case.scene, case.label, brute, "brute")
            found = ckpt.get(key)
            if found is None:
                reference = reference_maps(case.scene)
                run_b = run_case(case, brute, reference, keep_maps=True)
                run_f = run_case(case, final, reference, keep_maps=True)
                change = change_from(run_f.maps, run_b.maps)
                found = ckpt.put(key, {"label": case.label, **change, "brute_row": run_b.row, "final_row": run_f.row})
            rows[case.label] = found
            print(f"  brute {case.label}: dI={found['i_rel_l2']:.2e} dV={found['v_usage']:.3f}", flush=True)
    detail["brute"] = list(rows.values())
    write_scene_result(name, detail)


def direct_rows(case: Case, ckpt: common.Checkpoint, grids: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Plan line 406's two direct measurements at the given grid pairs (§2.2), with and without the straight path."""
    rows = []
    for field_n, det_n in grids:
        for label, m, n_sigma in (("225×3×2", (15, 15), 3), ("45×21×2", (15, 3), 21)):
            for model in ("ray", "straight"):
                config = JobConfig(
                    field_n=field_n, det_n=det_n, levels=BRUTE_LEVELS, m=m, n_sigma=n_sigma, surface_model=model
                )
                key = {
                    "rev": rev_of(case.scene.name),
                    "direct": label,
                    "field": field_n,
                    "det": det_n,
                    "model": model,
                    "case": case.label,
                }
                found = ckpt.get(key)
                if found is None:
                    result = run_scene(case.scene, config)
                    found = ckpt.put(
                        key,
                        {
                            "label": label,
                            "case": case.label,
                            "field_n": field_n,
                            "det_n": det_n,
                            "model": model,
                            "wall_s": result.seconds["total"],
                            "seconds": result.seconds,
                            "n_replays": result.n_replays,
                        },
                    )
                rows.append(found)
                print(f"  direct {label} {field_n}→{det_n} {model}: {found['wall_s']:.1f} s", flush=True)
    return rows


L5_WRONG_J = (0.0, 0.5, 0.9, 1.1, -1.0)  # planted: 0 is no beam shift, −1 a shift the wrong way
L5_MUST_CATCH = (0.0, 0.5)
L5_FRACTIONS = (0.25, 0.5, 1.0)
L5_FRACTIONS_OUTSIDE = (1.5, 2.0, 3.0, 4.0)  # on twice the field grid, so that the replay against it stays under π/2


def _det_negatives(detail: dict[str, Any]) -> list[dict[str, Any]]:
    """Each case's detector controls: a detector row that passes these could not fail."""
    rows = []
    for case in detail["cases"]:
        for row in case.get("det_controls", ()):
            if "not_applicable" in row:
                continue
            change = row["change"]
            observed = (
                f"dI {change['i_rel_l2']:.2e}, V 사용률 {change['v_usage']:.2f}, 면적 V {change['area_usage']:.2f}"
            )
            name = f"검출면 {row['title']}, {case['label']}"
            rows.append(
                {"name": name, "expected": "기준 맵에서 ¼ 규칙 초과", "observed": observed, "ok": row["failed"]}
            )
    return rows


def _det_not_applicable(detail: dict[str, Any]) -> list[str]:
    """The controls a frame cannot run, and why: they stay in the report."""
    return [
        f"검출면 대조 {row['title']}, {case['label']}: 해당 없음. {row['not_applicable']}"
        for case in detail["cases"]
        for row in case.get("det_controls", ())
        if "not_applicable" in row
    ]


def _rows_not_applicable(detail: dict[str, Any]) -> list[str]:
    """The rows each frame cannot fail, one line per frame and reason."""
    titles = {"final_vs_base": "최종 vs 기준점", "v_pixel_usage": "픽셀 V", "v_area_usage": "면적 V"}
    out = []
    for case in detail["cases"]:
        reasons: dict[str, list[str]] = {}
        for key, reason in case.get("not_applicable", {}).items():
            reasons.setdefault(reason, []).append(titles[key])
        for row in case.get("not_applicable_rows", ()):
            reasons.setdefault(row["reason"], []).append(row["row"])
        out.extend(f"{', '.join(rows)}, {case['label']}: 해당 없음. {reason}" for reason, rows in reasons.items())
    return out


def _demod_note(detail: dict[str, Any]) -> list[str]:
    """The estimator's own bias at 0.2f: what the gates are not."""
    rows = [
        (c["final_row"]["score"]["v_demod_bias_usage"], c["label"])
        for c in detail["cases"]
        if "v_demod_bias_usage" in c.get("final_row", {}).get("score", {})
    ]
    if not rows:
        return []
    value, label = max(rows)
    return [
        f"복조 V, 폭 0.2f: 추정기 자체의 편향이 사용률 최대 {value:.2f} ({label}). 판정이 아니다. "
        f"판정은 같은 추정기 비교와 폭 {DEMOD_GATE_WIDTH}f 절대값이다."
    ]


def _scan_negatives(detail: dict[str, Any]) -> list[dict[str, Any]]:
    """Off-centre 4-step frames: the estimator's bias, which the centred reading must not have and this one must
    show."""
    rows = []
    for row in detail["scans"]:
        if row["kind"] == "s_ts_four_step":
            observed = f"프레임 비대칭: 사용률 {row['v_dev_off_centre']:.2f}, 대칭: {row['v_dev']:.2f}"
            rows.append(
                {
                    "name": f"4-step 프레임 비대칭, d = {row['d_um']:g}",
                    "expected": "포락선 기울기로 V가 치우쳐 사용률 > 1",
                    "observed": observed,
                    "ok": row["v_dev_off_centre"] > 1.0,
                }
            )
    return rows


def _l5_negatives(detail: dict[str, Any]) -> list[dict[str, Any]]:
    """The wrong J that must be caught (plan line 286's control); the rest of the sensitivity stays in the detail."""
    rows = []
    for label, entry in detail["l5"].items():
        for row in entry.get("wrong_j", ()):
            if row["j_scale"] in L5_MUST_CATCH:
                observed = f"|I| rel L2 {row['i_rel_l2']:.2e}, V 사용률 {row['v_usage']:.2f}"
                rows.append(
                    {
                        "name": f"L5 J×{row['j_scale']:g}, {label}",
                        "expected": "브루트포스 비교가 잡는다",
                        "observed": observed,
                        "ok": row["caught"],
                    }
                )
    return rows


def l5_case(name: str, case: Case, entry: dict[str, Any] | None, ckpt: common.Checkpoint) -> dict[str, Any]:
    """One case's measurement (module docstring): at its final grid, or the scene's own before ``--accuracy``."""
    scene = case.scene
    if entry is not None and "final" in entry:
        grid = config_from(entry["final"])
    else:
        grid = JobConfig(surface_model="straight", allow_tilt_violation=not scene.replay_runnable)
    brute = replace(grid, levels=BRUTE_LEVELS, n_env=None, l3_rule=False)
    base_levels = _levels(scene) if scene.source.fwhm_um > 0.0 and grid.n_env is not None else BRUTE_LEVELS
    with_l5 = replace(grid, levels=base_levels | {"L5"})
    key = {
        "rev": rev_of(scene.name),
        "l5": case.label,
        "scene": scene.name,
        "brute": brute.key(),
        "l5_config": with_l5.key(),
    }
    found = ckpt.get(key)
    if found is not None:
        return found
    reference = reference_maps(scene)
    try:
        run_l5 = run_case(case, with_l5, reference, keep_maps=True)
    except LevelNotAvailable as ex:
        return ckpt.put(key, {"label": case.label, "refused": str(ex)})
    print(f"  {case.label} L5: {_row_line(run_l5.row)}", flush=True)
    run_brute_case = run_case(case, brute, reference, keep_maps=True)
    print(f"  {case.label} L0: {_row_line(run_brute_case.row)}", flush=True)
    change = change_from(run_l5.maps, run_brute_case.maps)
    wrong = []
    for scale in L5_WRONG_J:
        run_w = run_case(case, replace(with_l5, l5_j_scale=scale), reference, keep_maps=True)
        moved = change_from(run_w.maps, run_brute_case.maps)
        caught = moved["i_rel_l2"] > LIMIT_I or moved["v_usage"] > 1.0
        wrong.append({"j_scale": scale, "caught": caught, "score": run_w.row["score"], **moved})
        print(
            f"  {case.label} J×{scale:g}: dI={moved['i_rel_l2']:.2e} dV={moved['v_usage']:.3f} caught={caught}",
            flush=True,
        )
    inside = l5_validity(plan_job(scene, with_l5), L5_FRACTIONS)
    outside = []
    finer = replace(with_l5, field_n=2 * (grid.field_n or scene.field_n))
    if (finer.field_n or 0) <= 1024:
        outside = l5_validity(plan_job(scene, finer), L5_FRACTIONS_OUTSIDE)
    worst = max(r["rel_l2"] for r in inside)
    plan = plan_job(scene, with_l5)
    return ckpt.put(
        key,
        {
            "label": case.label,
            **change,
            "passed": change["i_rel_l2"] <= LIMIT_I and change["v_usage"] <= 1.0,
            "per_emitter_worst_rel_l2": worst,
            "config": with_l5.key(),
            "l5_row": run_l5.row,
            "brute_row": run_brute_case.row,
            "wrong_j": wrong,
            "validity": inside,
            "validity_outside": outside,
            "j": [arm.l5.j.tolist() for arm in plan.arms],
            "j_rays": [arm.l5.j_rays.tolist() for arm in plan.arms],
        },
    )


def run_l5_measure(name: str, only: int | None) -> None:
    detail = load_detail(name)
    ckpt = common.checkpoint(exp_name(name))
    entries = {c["label"]: c for c in detail["cases"]}
    with common.cpu_slots(1):
        for case in scene_cases(name):
            if only is not None and case.index != only:
                continue
            detail["l5"][case.label] = l5_case(name, case, entries.get(case.label), ckpt)
    write_scene_result(name, detail)


def _take_l5(entry: dict[str, Any], measured: dict[str, Any] | None) -> None:
    """A case's final combination takes L5, only when ``--l5`` measured it there and it passed."""
    if measured is None or not measured.get("passed") or not bool(entry.get("final")):
        raise SystemExit(f"{entry['label']}: L5 has not passed on this case: run --l5 and read the result")
    if measured["config"]["field_n"] != entry["final"]["field_n"]:
        raise SystemExit(f"{entry['label']}: --l5 ran on another grid than the final one: run it again")
    entry["final"] = measured["config"]
    entry["final_row"] = {
        **measured["l5_row"],
        "change": {k: measured[k] for k in ("i_rel_l2", "v_usage", "v_max_err")},
    }
    entry.setdefault("chosen", {})["l5"] = True


def adopt_l5(name: str, only: int | None) -> None:
    detail = load_detail(name)
    for entry in detail["cases"]:
        index = next(c.index for c in scene_cases(name) if c.label == entry["label"])
        if only is not None and index != only:
            continue
        _take_l5(entry, detail["l5"].get(entry["label"]))
        print(f"  {entry['label']}: final takes L5", flush=True)
    write_scene_result(name, detail)


def run_direct(name: str) -> None:
    case = scene_cases(name)[1 if len(scene_cases(name)) > 1 else 0]
    grids = [(128, 128)] if common.quick() else [(256, 256), (512, 512), (512, 1024)]
    with common.cpu_slots(1):
        rows = direct_rows(case, common.checkpoint(exp_name(name)), grids)
    detail = load_detail(name)
    detail["direct"] = rows
    write_scene_result(name, detail)


def job_changes_since(commit: str) -> list[str]:
    """What moved in ``JOB_SOURCES`` after ``commit``: commits not in ``NO_NUMBER_CHANGE``, an edit not committed, or
    that git cannot tell. Empty when the final's job is the job now."""
    log = common._git("log", "--full-history", "--no-merges", "--format=%H", f"{commit}..HEAD", "--", *JOB_SOURCES)
    status = common._git("status", "--porcelain", "--", *JOB_SOURCES)
    if log is None or status is None:
        return [f"git cannot compare {commit}"]
    return [*(c[:10] for c in log.split() if c not in NO_NUMBER_CHANGE), *(["uncommitted edit"] if status else [])]


def timed_refusals(name: str, detail: dict[str, Any]) -> list[str]:
    """Why an official run must not start on this result (module docstring): empty when it may."""
    known = {c.label for c in scene_cases(name)}
    have = {c["label"] for c in detail["cases"] if c.get("final")}
    out = []
    if known - have:
        out.append(f"no final combination for {sorted(known - have)}: run --accuracy")
    if have - known:
        out.append(f"cases the scene does not have: {sorted(have - known)}")
    for c in detail["cases"]:
        commit = c.get("final_commit")
        if commit is None:
            out.append(f"{c['label']}: no final_commit: run --stamp")
            continue
        changed = job_changes_since(commit)
        if changed:
            out.append(f"{c['label']}: final from {commit[:10]}, job files changed since: {changed}")
    return out


def run_timed(name: str, workers: int | None) -> None:
    """Only the final combination, ``TIMED_RUNS`` cold runs per case, through ``timed_section`` (preamble rule 7)."""
    detail = load_detail(name)
    if not detail["cases"]:
        raise SystemExit(f"{name}: no final combination yet: run --accuracy first")
    refusals = timed_refusals(name, detail)
    if refusals and common.official():
        raise SystemExit(f"{name}: an official run refuses this result: " + "; ".join(refusals))
    for text in refusals:
        print(f"  not official, going on: {text}", flush=True)
    forced = TIMED_WORKERS.get(name)
    if workers is None and forced:
        workers = forced[0]
    cases = {c.label: c for c in scene_cases(name)}
    per_case: list[dict[str, Any]] = []
    with common.timed_section() as rec, common.cpu_slots(1):
        for entry in detail["cases"]:
            case = cases.get(entry["label"])
            if case is None or not entry.get("final"):
                continue
            config = replace(config_from(entry["final"]), workers=workers)
            first = len(rec.samples_ms)
            for _ in range(1 if common.quick() else TIMED_RUNS):
                with rec.sample():
                    result = run_scene(case.scene, config)
            samples = rec.samples_ms[first:]
            per_case.append(
                {
                    "label": entry["label"],
                    "samples_ms": samples,
                    "max_ms": max(samples),
                    "seconds": result.seconds,
                    "m": list(result.m),
                    "n_sigma": result.n_sigma,
                    "n_nodes": result.n_nodes,
                    "n_replays": result.n_replays,
                    "workers": workers or wfft.fft_threads(),
                    "final_commit": entry.get("final_commit"),
                }
            )
            print(f"  timed {entry['label']}: {max(samples) / 1e3:.1f} s {result.seconds}", flush=True)
    exp = exp_name(name)
    prior = common.read_result(exp) or {}
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    criteria = [
        common.Criterion(**{k: c[k] for k in fields}) for c in prior.get("criteria", []) if c["name"] != "완성 시간"
    ]
    worst = max(per_case, key=lambda c: c["max_ms"])
    note = "5회 최대값" + ("" if common.official() else ", 잠정 단일 스레드")
    criteria.append(
        common.Criterion("완성 시간", worst["max_ms"] / 1e3, LIMIT_S, "<=", case=worst["label"], unit="s", note=note)
    )
    failed = [c.name for c in criteria if not c.passed]
    if not common.official() or (not failed and not prior.get("negative_controls")):
        verdict = "미완료"
    elif failed:
        verdict = "사용자 보고"  # plan row E2, RK2: measured and out of reach, not still to do
    else:
        verdict = "복구" if _recovery(detail) else "합격"
    summary = (
        f"{name}: 최종 조합 시간 측정 ({'공식' if common.official() else '잠정'}), 최악 {worst['max_ms'] / 1e3:.1f} s"
    )
    notes = [n for n in prior.get("notes_ko", []) if not n.startswith(TIMED_TABLE)]  # an earlier pass's table
    if forced and forced[1] not in notes:
        notes = [*notes, forced[1]]
    if verdict == "사용자 보고":
        missed = "60 s 불가, " if worst["max_ms"] / 1e3 > LIMIT_S else ""
        summary += f". {missed}기준 미달: {', '.join(failed)}. 표는 timing.per_case와 notes_ko"
        table = "; ".join(f"{c['label']} {c['max_ms'] / 1e3:.1f} s" for c in per_case)
        notes = [*notes, f"{TIMED_TABLE} {table}"]
    common.write_result(
        exp,
        verdict,
        summary,
        criteria,
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=prior.get("negative_controls", []),
        checked_range=prior.get("checked_range", {}),
        timing=rec.timing(per_case=per_case),
        params=prior.get("params", {}),
        notes_ko=notes,
    )


def run_one(name: str, index: int, text: str) -> None:
    """A single job from a JSON config: for looking at one setting by hand. Writes nothing."""
    case = scene_cases(name)[index]
    args = json.loads(text)
    if "levels" in args:
        args["levels"] = frozenset(args["levels"])
    if "m" in args:
        args["m"] = tuple(args["m"])
    with common.cpu_slots(1):
        run = run_case(case, JobConfig(**args), reference_maps(case.scene))
    print(json.dumps(run.row, ensure_ascii=False, indent=1, default=float))


def list_cases(name: str) -> None:
    for case in scene_cases(name):
        _, info = rule_of(case.scene)
        print(f"[{case.index}] {case.label}: {json.dumps(info, ensure_ascii=False, default=float)}")


# --- this lane's proof (results/E2.core) ----------------------------------------------------------------------------


def run_proof() -> int:
    """The job on small scenes end to end against the dense reference, with the negative controls and the two direct
    measurements: lane row p0-samples. T3 lanes run the protocol itself; these numbers are provisional."""
    ckpt = common.checkpoint("E2.core")
    quick = common.quick()
    temporal = Case(0, "S-T alpha=2", bs.s_t(2.0))
    straddle = Case(1, "S-T 66±24", bs.s_t(2.0, 33.0))
    shear = Case(2, "S-TS d=133,opd=4", bs.s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0)))
    wide = Case(3, "S-TS d=1391,opd=0", bs.s_ts(1391.0, delta_t_for_opd_mm(0.0, 1391.0)))
    half = Case(4, "S-S u=1.5", bs.s_s(bs.d_for_u_um(1.5, 0.2)))
    n = 128 if quick else 256
    grids = {"field_n": n, "det_n": n}
    fringe = {"field_n": n, "det_n": 512}
    point = {"levels": LEVELS_POINT, "n_env": 1, "surface_model": "straight"}
    extent = {"levels": LEVELS_EXTENT, "n_env": 1, "surface_model": "straight"}
    plain = {"levels": BRUTE_LEVELS}
    runs = [
        (temporal, "L0 ray", JobConfig(**fringe, surface_model="ray", **plain)),
        (temporal, "L1 + L3, 펼침", JobConfig(**fringe, **point)),
        (straddle, "L0 ray", JobConfig(**fringe, surface_model="ray", **plain)),
        (straddle, "L1 + L3, 펼침", JobConfig(**fringe, **point)),
        (shear, "L0 ray", JobConfig(**grids, surface_model="ray", **plain)),
        (shear, "L1′ + L3, 펼침", JobConfig(**grids, **extent)),
        (wide, "L0 펼침", JobConfig(**grids, surface_model="straight", **plain)),
        (wide, "L1′ + L3, 펼침", JobConfig(**grids, **extent)),
        (half, "L0 ray", JobConfig(**grids, surface_model="ray", **plain)),
        (half, "L0 펼침", JobConfig(**grids, surface_model="straight", **plain)),
    ]
    rows: list[dict[str, Any]] = []
    brute: dict[str, Maps] = {}
    criteria: list[common.Criterion] = []
    not_applicable: set[str] = set()
    with common.cpu_slots(1):
        for case, title, config in runs:
            key = {"rev": REV, "proof": case.label, "title": title, "config": config.key()}
            path = map_dir("core") / f"{common.param_hash(key)}.npz"
            row = ckpt.get(key)
            if row is None or not path.is_file():
                run = run_case(case, config, reference_maps(case.scene), keep_maps=True)
                run.maps.save(path)
                row = ckpt.put(key, {"case": case.label, "title": title, **run.row})
            maps = Maps.load(path)
            row = dict(row)
            pinned = frame_not_applicable({"final_row": row}, case.scene)
            not_applicable.update({f"{case.label}: {reason}" for reason in pinned.values()})
            if case.label in brute:
                row["vs_first"] = change_from(maps, brute[case.label])
                criteria.append(
                    common.Criterion(
                        "vs L0 |I| rel L2", row["vs_first"]["i_rel_l2"], LIMIT_I, "<=", case=f"{case.label}, {title}"
                    )
                )
                if "v_pixel_usage" not in pinned:
                    criteria.append(
                        common.Criterion(
                            "vs L0 V 사용률", row["vs_first"]["v_usage"], 1.0, "<=", case=f"{case.label}, {title}"
                        )
                    )
            else:
                brute[case.label] = maps
            s = row["score"]
            where = f"{case.label}, {title}"
            if "v_pixel_usage" not in pinned:
                criteria.append(
                    common.Criterion("픽셀 V 사용률 (조밀 기준)", s["v_pixel_usage"], 1.0, "<=", case=where)
                )
            criteria.append(common.Criterion("세기 rel L2 (조밀 기준)", s["i_rel_l2_ref"], LIMIT_I, "<=", case=where))
            if "v_area_usage" in s:
                criteria.append(common.Criterion("면적 V 사용률", s["v_area_usage"], 1.0, "<=", case=where))
            if (case is half and title == "L0 펼침") or "L3" in title:  # what a run would use, not brute force
                criteria.append(
                    common.Criterion(
                        "잠정 시간", row["wall_s"], LIMIT_S, "<=", case=where, unit="s", note="단일 스레드"
                    )
                )
            rows.append(row)
            print(f"  {where}: {_row_line(row)}", flush=True)
        negatives: list[dict[str, Any]] = []
        for scene_name in ("S-T", "S-S", "S-TS"):
            negatives.extend(run_negatives_for_core(scene_name, ckpt))
        direct = direct_rows(shear, ckpt, [(128, 128)] if quick else [(256, 256)])
        # L5 (lead's request for far S-S): the case that asked for it, and the middle of the far range.
        l5_rows = {}
        for u, index in () if quick else ((5.5, 5), (41.5, 8)):
            far = Case(index, f"S-S far u={u:g}", bs.s_s(bs.d_for_u_um(u, 1.0), far=True))
            l5_rows[far.label] = l5_case("core", far, None, ckpt)
    for label, entry in l5_rows.items():
        criteria.append(common.Criterion("L5 vs 브루트포스 |I| rel L2", entry["i_rel_l2"], LIMIT_I, "<=", case=label))
        criteria.append(common.Criterion("L5 vs 브루트포스 V 사용률", entry["v_usage"], 1.0, "<=", case=label))
        usage = entry["l5_row"]["score"]["v_pixel_usage"]
        criteria.append(common.Criterion("L5 픽셀 V 사용률 (조밀 기준)", usage, 1.0, "<=", case=label))
        wall = entry["l5_row"]["wall_s"]
        criteria.append(common.Criterion("L5 잠정 시간", wall, LIMIT_S, "<=", case=label, unit="s", note="단일 스레드"))
    negatives.extend(_l5_negatives({"l5": l5_rows}))
    common.write_detail("E2.core", {"rows": rows, "direct": direct, "negatives": negatives, "l5": l5_rows})
    good = all(c.passed for c in criteria) and all(n["ok"] for n in negatives)
    common.write_result(
        "E2.core",
        "합격" if good else "사용자 보고",
        "작은 장면 끝에서 끝까지: 조밀 기준 대비 작업 전체와 음성 대조 (시간은 단일 스레드 잠정)",
        criteria,
        negative_controls=negatives,
        checked_range={
            "frames": [r["case"] + ": " + r["title"] for r in rows],
            "u": [0.56, 1.5, 5.8],
            "opd_um": [0.0, 4.0, 66.0],
            "not_checked": "렌즈 팔, 유리판은 T3 lane의 --accuracy. 512² 이상은 T3.",
        },
        timing={"official": False, "samples_ms": [1e3 * r["wall_s"] for r in rows], "note": "단일 스레드"},
        params={
            "rev": REV,
            "rows": [{k: r[k] for k in ("case", "title", "m", "n_sigma", "n_nodes", "wall_s")} for r in rows],
        },
        notes_ko=[
            "최종 수치는 T3 lane과 lead drain에서 나온다. 여기 수치는 잠정이다.",
            "계획 관련 발견: (1) AC-33의 '49 µm에서 V ≥ 0.9'는 |γ|다. 그 픽셀의 V는 0.513이다(기운 팔의 빔이 0.6 mm "
            "어긋남). 프레임 중심을 49 µm에 두면 밝은 픽셀에서 V = 0.995. (2) 프레임 중심 D_max 결함은 세기 ≥ 10 % "
            "픽셀에서 안 잡히고(사용률 0.05) 문턱 1e-3에서 잡힌다(4.24). (3) L = 10 조밀 FT 봉우리는 §6.5 표의 "
            "닫힌식보다 1.2 µm 작다.",
            "L5 J×−1은 정수 λ 프레임에서 잡히지 않는다: 대칭 발광점 격자에서는 J의 부호가 세기에 보이지 않는다. "
            "d + λ/4 프레임의 S-S 음성 대조가 부호를 잡는다.",
            *[f"픽셀 V, {text}" for text in sorted(not_applicable)],
        ],
    )
    return 0


def run_negatives_for_core(name: str, ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    rows = []
    for title, expected, control in negative_controls(name):
        key = {"rev": REV, "core-negative": title, "scene": name}
        found = ckpt.get(key)
        if found is None:
            caught, observed = control()
            found = ckpt.put(
                key, {"name": f"{name}: {title}", "expected": expected, "observed": observed, "ok": bool(caught)}
            )
        rows.append(found)
        print(f"  negative: {found}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene")
    parser.add_argument("--case", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument("--negatives", action="store_true")
    parser.add_argument("--scans", action="store_true")
    parser.add_argument("--brute", action="store_true")
    parser.add_argument("--l5", action="store_true")
    parser.add_argument("--adopt-l5", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--timed", action="store_true")
    parser.add_argument("--workers", type=int, help="--timed: job threads, 4 by default in an official section")
    parser.add_argument("--stamp", action="store_true", help="final_commit from the checkpoints: no job")
    parser.add_argument("--one")
    parser.add_argument("--proof", action="store_true")
    args = parser.parse_args(argv)
    if args.proof:
        return run_proof()
    if args.scene is None:
        parser.error("--scene is required")
    name = args.scene
    if name not in SCAN_CASES:
        parser.error(f"unknown scene {name!r}; known: {sorted(SCAN_CASES)}")
    if args.list:
        list_cases(name)
    elif args.one is not None:
        run_one(name, args.case or 0, args.one)
    elif args.timed:
        run_timed(name, args.workers)
    elif args.stamp:
        stamp_final(name)
    elif args.l5:
        run_l5_measure(name, args.case)
    elif args.adopt_l5:
        adopt_l5(name, args.case)
    else:
        everything = not (args.accuracy or args.negatives or args.scans or args.brute or args.direct)
        if args.accuracy or everything:
            run_accuracy(name, args.case)
        if args.negatives or everything:
            run_negative_controls(name)
        if args.scans or everything:
            run_scans(name)
        if args.brute or everything:
            run_brute(name, args.case)
        if args.direct:
            run_direct(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
