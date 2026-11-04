"""E2, scene S-T: what only this scene asks for (plan 647-654, 777; lane sheet p0-e2-st). The protocol is the driver's.

    uv run python scripts/bench_p0/e2_samples.py --scene S-T --accuracy   # and --negatives, --scans, --brute, --direct
    uv run python scripts/bench_p0/e2_scene_S-T.py                        # this script: every section, then the fold
    uv run python scripts/bench_p0/e2_scene_S-T.py --only gates ladder    # some sections, no fold

Run it after the driver and again after any driver mode other than ``--timed``, which rewrites ``E2.S-T.json`` without
what this script folds in; ``--timed`` keeps it. It resumes from checkpoints.

Sections (``results/E2.S-T.extra.detail.json``)
    ``forbidden``: plan line 654. The forbidden quadratures measured again: quantile samples (``sample_spectrum``, F7)
    and Gauss-Hermite (F15), against the dense FT, with the rule's trapezoid beside them.

    ``gates``: every frame through the rule's N and through the planted defects, compared with the dense reference **on
    every detector pixel**, at each intensity threshold: pixels, how many of them the window blanked (their V is exactly
    0: a pass there tests nothing), the largest V error and its usage of the §6.4 tolerance, the pixels over the
    tolerance, the beam power they hold, the largest intensity error relative to the peak, and the worst pixel. This is
    what says what the 10 % gate of plan line 664 would miss. The straddling frame's V ≤ 0.02 (plan line 653) is judged
    here, on all pixels.

    ``ladder``: N from the rule downward on the frames with the widest OPD range, the same gates: the lowest N each gate
    would have accepted.

    ``centres``: the rule's N with the frame's centre OPD from 0 to well beyond the window: the rule's checked range at
    α = 2 mrad, and the fraction of lit pixels that tell nothing because the window blanked them.

    ``floor``: why the correct job leaves the reference on dim pixels, whatever N and the grids are: the collimator's
    focal length with the beam kept (the paraxial lens phase ``r²/2f`` on an exact sphere leaves ``k·r⁴/(8f³)``, which
    the reference's collimated Gaussian does not have) and the source's cone (``GAUSS_CONE_WIDTHS``·θ, the beam's edge).
    The cone is widened by a monkeypatch in this process only. This is what limits how far plan line 664's threshold can
    come down.

    ``demod``: the driver gates demodulated V (§6.2) on the job against the reference through the same estimator. Here
    that comparison and the estimator's own bias on the reference's exact intensity, at the filter widths in
    ``DEMOD_WIDTHS``, for G0 and M1; the driver's score at L0 beside them. A planted low N must fail the comparison.
    ``metrics.demodulate`` keeps its default.

    ``common``: one setting for all frames, the largest of the frames' final grids and envelope nodes, against each
    frame's base maps. A program does not pick grids frame by frame from a table it has never seen.

Fold: the straddling frame's criterion and negative control, the demodulation gate's negative control, the notes and
the one setting's proposal go in ``results/E2.S-T.json``. Times here are provisional and single-threaded. Nothing here
sets ``OPTRAY_BENCH_OFFICIAL``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
from proto import metrics as mt
from proto import references as rf
from proto import scene_path
from proto.fringe_job import JobConfig, plan_job, run_scene
from proto.sampling import FWHM_PER_SIGMA, Band, gamma_rule, spectrum_nodes, window_half_width

from optray.contracts.source_imaging_types import Spectrum
from optray.sources import led_section
from optray.sources.led import sample_spectrum
from tests.data import bench_scenes as bs

EXP = "E2.S-T"
EXTRA = "E2.S-T.extra"
REV = "st-3"
CENTER_UM, FWHM_UM = 0.53, 0.03
LIMIT_STRADDLE_V = 0.02  # plan line 653
STRADDLE_GATE = "I>=1e-08"  # the source's 3θ cone ends at exp(−18) = 1.5e-8 of the peak: the frame's whole OPD range
STRADDLE_NAME = "창 걸침 프레임 V"
STRADDLE_CONTROL = "창 걸침 프레임, 고정 N = 21"
DEMOD_CONTROL = "복조 V 작업 vs 기준, 심은 N = 14"
BEAM_W_MM = 2.0  # θ·f of the scene
THRESHOLDS = (
    0.1,
    0.05,
    0.02,
    0.01,
    5e-3,
    2e-3,
    1e-3,
    5e-4,
    1e-4,
    1e-5,
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-11,
    1e-12,
    1e-13,
    1e-14,
    0.0,
)
LADDER_GATES = (0.1, 1e-2, 5e-3, 1e-3, 1e-4)
CENTRE_GATES = (0.1, 1e-3, 1e-4, 1e-8, 0.0)
CANDIDATE_GATES = (1e-3, 1e-4)
FLOOR_GATES = (0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 0.0)
PROFILE_R_MM = (2.0, 3.0, 4.0, 5.0)
BOTH_ARMS = 1e-3  # plan line 268: both arms at least this × their peak
GRIDS = {"field_n": 128, "det_n": 512}  # the driver's controls run here
FRAMES: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.25, 0.0),
    (0.5, 0.0),
    (1.0, 0.0),
    (2.0, 0.0),
    (2.0, 6.0),
    (2.0, 23.9),
    (2.0, 33.0),
)
LADDER_FRAMES: tuple[tuple[float, float], ...] = ((1.0, 0.0), (2.0, 0.0), (2.0, 6.0))
CENTRE_OFFSETS_UM = (0.0, 3.0, 6.0, 12.0, 18.0, 23.9, 28.0, 33.0, 40.0, 50.0, 75.0, 150.0, 413.0)
DEMOD_FRAMES: tuple[tuple[float, float], ...] = ((0.25, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 6.0))
DEMOD_WIDTHS = (0.2, 0.3, 0.4)  # σ_f/|f|; 0.2 is the default. Without the DC lobe 0.4 leaks as little: exp(−12.5)
DEMOD_GATES = (0.5, 0.2, 0.1)
DEMOD_PLANTED_N = 14  # (2, 6): half the rule's N, which the driver's δσ ladder shows failing on the mutual term
DEMOD_SCORES = ("v_demod_usage", "v_demod_abs_usage", "v_demod_bias_usage")
FLOOR_CASES: tuple[tuple[float, float, float, float, int], ...] = (  # alpha, offset, f_mm, cone widths, field_n
    (2.0, 6.0, 100.0, 3.0, 128),
    (2.0, 6.0, 100.0, 3.0, 256),
    (2.0, 6.0, 200.0, 3.0, 128),
    (2.0, 6.0, 400.0, 3.0, 128),
    (2.0, 6.0, 800.0, 3.0, 128),
    (2.0, 6.0, 100.0, 4.0, 128),
    (2.0, 6.0, 100.0, 5.0, 128),
    (2.0, 6.0, 800.0, 4.0, 128),
    (2.0, 33.0, 100.0, 3.0, 128),
    (2.0, 33.0, 100.0, 4.0, 128),
    (2.0, 33.0, 800.0, 4.0, 128),
)


def label(alpha: float, offset: float) -> str:
    return f"alpha={alpha:g},offset={offset:g}"


# --- forbidden quadratures (plan line 654) --------------------------------------------------------------------------


def _sum_gamma(sigma: np.ndarray, weight: np.ndarray, d_um: np.ndarray) -> np.ndarray:
    out = np.empty(d_um.size, np.complex128)
    for start in range(0, d_um.size, 2048):
        chunk = d_um[start : start + 2048]
        out[start : start + 2048] = np.exp(-2j * np.pi * np.outer(chunk, sigma)) @ weight
    return out


def _beyond(sigma: np.ndarray, weight: np.ndarray, scan: np.ndarray) -> dict[str, float]:
    """The largest ``|γ|`` of a quadrature on ``scan``: to 60 µm, the reach of this scene's frames, and on all of it."""
    values = np.abs(_sum_gamma(sigma, weight, scan))
    near = int(np.argmax(np.where(scan <= 60.0, values, -1.0)))
    far = int(np.argmax(values))
    return {
        "max_gamma_to_60um": float(values[near]),
        "at_um": float(scan[near]),
        "max_gamma_all": float(values[far]),
        "at_um_all": float(scan[far]),
    }


def forbidden() -> dict[str, Any]:
    """F7 and F15 measured here: ``|γ|`` where it should be 0.5 and where it should be 0. F15 does not say which
    variable its Gauss-Hermite ran in, so both are here: the nodes on a Gaussian in σ and on the real one in λ."""
    band = Band(CENTER_UM, FWHM_UM)
    closed = rf.closed_form_fwhm(CENTER_UM, FWHM_UM)
    dense = rf.coherence_fwhm(CENTER_UM, FWHM_UM)
    half = np.array([0.5 * dense])
    wl, weight = sample_spectrum(Spectrum(CENTER_UM, FWHM_UM, 9))
    quantile = abs(complex(_sum_gamma(1.0 / wl, weight, half)[0]))
    truth = abs(complex(rf.gamma(half, CENTER_UM, FWHM_UM)[0]))
    start = 3.0 * closed
    scan = np.arange(start, 200.0, 0.02)
    hermite = []
    for n in (9, 15, 21, 51):
        x, w = np.polynomial.hermite.hermgauss(n)
        w = w / math.sqrt(math.pi)
        lam = CENTER_UM + math.sqrt(2.0) * (FWHM_UM / FWHM_PER_SIGMA) * x
        in_sigma = _beyond(band.sigma0 + math.sqrt(2.0) * band.s_sigma * x, w, scan)
        hermite.append({"n": n, "in_sigma": in_sigma, "in_lambda": _beyond(1.0 / lam, w, scan)})
    dense_at = np.array([start, 60.0, 200.0])
    reach = window_half_width(band)  # the window's edge is where the rule's alias comes closest
    nodes = spectrum_nodes(band, d_max_um=reach)
    in_range = scan[scan <= reach]
    return {
        "delta_fwhm_closed_um": closed,
        "delta_fwhm_dense_um": dense,
        "at_um": float(half[0]),
        "quantile_n9_at_half_fwhm": quantile,
        "dense_at_half_fwhm": truth,
        "search_from_um": start,
        "gauss_hermite": hermite,
        "dense_gamma_at": {f"{d:g}": abs(complex(rf.gamma(np.array([d]), CENTER_UM, FWHM_UM)[0])) for d in dense_at},
        "rule_trapezoid": {
            "n": nodes.n,
            "range_um": [start, reach],
            "max_gamma_in_range": float(np.max(np.abs(gamma_rule(nodes, in_range)))),
        },
    }


# --- gates ----------------------------------------------------------------------------------------------------------


class Reference:
    """The dense reference of one frame on one detector grid, kept while N changes."""

    def __init__(self, scene: bs.Scene, n: int) -> None:
        model = rf.UnfoldedScene(scene)
        self.maps = model.pixel_maps(n)
        points, self.pitch = model.detector_points(n)
        self.opd_um = model.opd_um(points)
        self.intensity = self.maps.intensity
        self.v = self.maps.v_map
        self.tolerance = mt.v_tolerance(self.v)
        self.n = n
        self.power = float(self.intensity.sum())


def gate_rows(maps: e2.Maps, ref: Reference, gates: tuple[float, ...] = THRESHOLDS) -> list[dict[str, Any]]:
    """One row per intensity threshold, plus both-arms and the pixels the window left, on all pixels of the grid."""
    if maps.n != ref.n:
        raise ValueError(f"maps on {maps.n}, reference on {ref.n}")
    v = maps.v_map
    err = np.abs(v - ref.v)
    usage = err / ref.tolerance
    product = maps.ia * maps.ib
    gamma = np.where(product > 0.0, np.abs(maps.mutual) / np.sqrt(np.where(product > 0.0, product, 1.0)), 0.0)
    scale = float(np.sum(maps.intensity * ref.intensity) / np.sum(ref.intensity * ref.intensity))
    i_err = np.abs(maps.intensity / scale - ref.intensity) / float(ref.intensity.max())
    blank = maps.mutual == 0.0
    peak = float(ref.intensity.max())

    def row(name: str, mask: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {"gate": name, "n": int(mask.sum())}
        if not mask.any():
            return out
        k = np.unravel_index(int(np.argmax(np.where(mask, usage, -1.0))), usage.shape)
        over = mask & (usage > 1.0)
        out.update(
            {
                "n_blank": int(np.count_nonzero(blank[mask])),
                "usage": float(usage[k]),
                "v_err": float(err[mask].max()),
                "v_max": float(v[mask].max()),
                "v_ref_max": float(ref.v[mask].max()),
                "gamma_max": float(gamma[mask].max()),
                "n_over": int(over.sum()),
                "power_over": float(ref.intensity[over].sum()) / ref.power,
                "i_err_of_peak": float(i_err[mask].max()),
                "i_max_of_peak": float(ref.intensity[mask].max()) / peak,
                "opd_um": [float(ref.opd_um[mask].min()), float(ref.opd_um[mask].max())],
                "worst": {
                    "x_mm": float((k[1] - ref.n // 2) * ref.pitch),
                    "y_mm": float((k[0] - ref.n // 2) * ref.pitch),
                    "opd_um": float(ref.opd_um[k]),
                    "i_of_peak": float(ref.intensity[k]) / peak,
                    "v": float(v[k]),
                    "v_ref": float(ref.v[k]),
                    "gamma": float(gamma[k]),
                },
            }
        )
        return out

    rows = [row(f"I>={t:g}", ref.intensity >= t * peak) for t in gates]
    ia, ib = ref.maps.arm_intensity
    rows.append(row("both_arms>=1e-3", (ia >= BOTH_ARMS * float(ia.max())) & (ib >= BOTH_ARMS * float(ib.max()))))
    rows.append(row("not_blanked", ~blank))
    return rows


def run_gates(
    scene: bs.Scene,
    config: JobConfig,
    ref: Reference,
    rule: e2.Maps | None = None,
    gates_at: tuple[float, ...] = THRESHOLDS,
) -> dict[str, Any]:
    """The gates of one job; ``rule``: the same job at the rule's N, to say what this one changes in the image."""
    result = run_scene(scene, config)
    maps = e2.Maps.of(result)
    pairs = result.d_max.get("0,1", {})
    change = {}
    if rule is not None:
        difference = maps.intensity - rule.intensity
        change = {
            "i_change_of_peak": float(np.max(np.abs(difference))) / float(rule.intensity.max()),
            "i_change_rel_l2": mt.rel_l2(maps.intensity, rule.intensity),
        }
    return {
        **change,
        "n_sigma": result.n_sigma,
        "n_sigma_rule": result.n_sigma_rule,
        "n_nodes": result.n_nodes,
        "d_max_um": pairs.get("d_max_um"),
        "d_g_um": pairs.get("d_g_um"),
        "window_um": pairs.get("window_um"),
        "defects": list(result.defects),
        "wall_s": result.seconds["total"],
        "rows": gate_rows(maps, ref, gates_at),
    }


def _grids() -> dict[str, int]:
    return {"field_n": 128, "det_n": 128} if common.quick() else GRIDS


def gates(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    grids = _grids()
    base = JobConfig(levels=e2.BRUTE_LEVELS, surface_model="straight", **grids)
    variants: dict[str, dict[str, Any]] = {
        "rule": {},
        "d_max_center": {"defect": "d_max_center"},
        "n21": {"n_sigma": 21},
        "l1_l3": {"levels": e2.LEVELS_POINT, "n_env": 1},
    }
    out = []
    for alpha, offset in FRAMES:
        scene = bs.s_t(alpha, offset)
        ref = Reference(scene, plan_job(scene, base).det.nx)
        rule: e2.Maps | None = None
        for name, change in variants.items():
            config = replace(base, **change)
            key = {"rev": REV, "section": "gates", "frame": label(alpha, offset), "variant": name, "cfg": config.key()}
            found = ckpt.get(key)
            if found is None:
                if name != "rule" and rule is None:
                    rule = e2.Maps.of(run_scene(scene, base))
                record = run_gates(scene, config, ref, None if name == "rule" else rule)
                found = ckpt.put(key, {"frame": label(alpha, offset), "variant": name, **record})
            out.append(found)
            first, dim = found["rows"][0], found["rows"][6]
            print(
                f"  gates {found['frame']} {name}: N={found['n_sigma']}/{found['n_sigma_rule']} "
                f"10%: use {first['usage']:.3f} blank {first['n_blank']}/{first['n']}; "
                f"1e-3: use {dim['usage']:.3f} blank {dim['n_blank']}/{dim['n']}",
                flush=True,
            )
    return out


def ladder(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    grids = _grids()
    base = JobConfig(levels=e2.BRUTE_LEVELS, surface_model="straight", **grids)
    out = []
    for alpha, offset in LADDER_FRAMES[:1] if common.quick() else LADDER_FRAMES:
        scene = bs.s_t(alpha, offset)
        plan = plan_job(scene, base)
        ref = Reference(scene, plan.det.nx)
        rule = plan.n_sigma_rule
        rows = []
        for n in range(rule, 5, -1):
            config = replace(base, n_sigma=n)
            key = {"rev": REV, "section": "ladder", "frame": label(alpha, offset), "n": n, "cfg": config.key()}
            found = ckpt.get(key)
            if found is None:
                maps = e2.Maps.of(run_scene(scene, config))
                table = gate_rows(maps, ref, LADDER_GATES)
                found = ckpt.put(
                    key,
                    {
                        "n": n,
                        "usage": {r["gate"]: r.get("usage") for r in table},
                        "i_err_of_peak": {r["gate"]: r.get("i_err_of_peak") for r in table},
                    },
                )
            rows.append(found)
        lowest: dict[str, int | None] = {}
        for gate in rows[0]["usage"]:
            lowest[gate] = None
            for r in rows:  # from the rule downward, until the gate first refuses
                if r["usage"][gate] is None or r["usage"][gate] > 1.0:
                    break
                lowest[gate] = r["n"]
        out.append({"frame": label(alpha, offset), "n_rule": rule, "lowest_n_passing": lowest, "rows": rows})
        print(f"  ladder {label(alpha, offset)}: rule {rule}, lowest passing {lowest}", flush=True)
    return out


def centres(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    grids = _grids()
    config = JobConfig(levels=e2.BRUTE_LEVELS, surface_model="straight", **grids)
    out = []
    offsets = CENTRE_OFFSETS_UM[:3] if common.quick() else CENTRE_OFFSETS_UM
    for offset in offsets:
        scene = bs.s_t(2.0, offset)
        key = {"rev": REV, "section": "centres", "offset": offset, "cfg": config.key()}
        found = ckpt.get(key)
        if found is None:
            ref = Reference(scene, plan_job(scene, config).det.nx)
            found = ckpt.put(key, {"offset_um": offset, **run_gates(scene, config, ref, gates_at=CENTRE_GATES)})
        out.append(found)
        rows = {r["gate"]: r for r in found["rows"]}
        print(
            f"  centre {offset:g}: N={found['n_sigma_rule']} d_g={found['d_g_um']:.1f} "
            f"10% use {rows['I>=0.1']['usage']:.3f} blank {rows['I>=0.1']['n_blank']}/{rows['I>=0.1']['n']}, "
            f"all V max {rows['I>=0']['v_max']:.2e}",
            flush=True,
        )
    return out


# --- what sets the correct job's dim pixels --------------------------------------------------------------------------


def _with_focal(alpha: float, offset: float, f_mm: float) -> bs.Scene:
    """``s_t`` with another collimator and the same beam: θ = w/f, the emitter still in the front focal plane."""
    scene = bs.s_t(alpha, offset)
    led = bs._mich_led((0.0, 0.0), bs.LED_FWHM_UM, BEAM_W_MM / f_mm, BEAM_W_MM, f_mm)
    return replace(scene, parts=(bs._mich_collimator(10.0, f_mm), *scene.parts[1:]), source=led)


@contextlib.contextmanager
def _cone(widths: float) -> Iterator[None]:
    """The source's cone in θ, in this process only: ``src`` does not change in P0."""
    before = led_section.GAUSS_CONE_WIDTHS
    led_section.GAUSS_CONE_WIDTHS = scene_path.GAUSS_CONE_WIDTHS = widths
    try:
        yield
    finally:
        led_section.GAUSS_CONE_WIDTHS = scene_path.GAUSS_CONE_WIDTHS = before


def _arm_b_profile() -> list[dict[str, float]]:
    """``ln(I_job/I_ref)`` of the untilted arm along the detector's y, against the prediction: the residual phase
    ``k·r⁴/(8f³)`` turns rays inward by ``L·r³/(2f³)``, and the Gaussian tail and the focusing follow; the emission
    pattern in θ and the sphere's 1/R² are the terms of order ``f⁻²``. The last column leaves the phase out."""
    scene = bs.s_t(0.0)
    config = JobConfig(levels=e2.BRUTE_LEVELS, surface_model="straight", field_n=128, det_n=GRIDS["det_n"], n_sigma=2)
    result = run_scene(scene, config)
    maps = e2.Maps.of(result)
    model = rf.UnfoldedScene(scene)
    ref = model.pixel_maps(maps.n)
    f_mm, length_mm = model.f_mm, model.arms[1].length_mm
    pitch = 2.0 * scene.detector.half_width_mm / maps.n
    centre = maps.n // 2
    scale = float(maps.ib[centre, centre] / ref.arm_intensity[1][centre, centre])
    rows = []
    for r_mm in PROFILE_R_MM:
        k = centre + round(r_mm / pitch)
        at = (k - centre) * pitch
        measured = math.log(float(maps.ib[k, centre]) / scale / float(ref.arm_intensity[1][k, centre]))
        turn = length_mm / (2.0 * f_mm**3)  # δr = turn·r³
        tail = -(4.0 / BEAM_W_MM**2) * turn * at**4
        focusing = 4.0 * turn * at**2
        slope = at / f_mm
        pattern = (4.0 / 3.0) * slope**4 / (BEAM_W_MM / f_mm) ** 2 - slope**2
        rows.append(
            {
                "r_mm": at,
                "measured": measured,
                "predicted": tail + focusing + pattern,
                "predicted_without_phase": pattern,
            }
        )
    return rows


def floor(ckpt: common.Checkpoint) -> dict[str, Any]:
    key = {"rev": REV, "section": "floor_profile", "r": list(PROFILE_R_MM)}
    profile = ckpt.get(key)
    if profile is None:
        profile = ckpt.put(key, _arm_b_profile())
    for row in profile:
        print(f"  floor profile {row}", flush=True)
    out = []
    for alpha, offset, f_mm, widths, field_n in FLOOR_CASES:
        scene = _with_focal(alpha, offset, f_mm)
        config = JobConfig(levels=e2.BRUTE_LEVELS, surface_model="straight", field_n=field_n, det_n=GRIDS["det_n"])
        key = {"rev": REV, "section": "floor", "case": [alpha, offset, f_mm, widths], "cfg": config.key()}
        found = ckpt.get(key)
        if found is None:
            with _cone(widths):
                result = run_scene(scene, config)
            ref = Reference(scene, result.det.nx)
            maps = e2.Maps.of(result)
            table = gate_rows(maps, ref, FLOOR_GATES)
            scale = float(np.sum(maps.intensity * ref.intensity) / np.sum(ref.intensity * ref.intensity))
            found = ckpt.put(
                key,
                {
                    "frame": label(alpha, offset),
                    "f_mm": f_mm,
                    "cone_widths": widths,
                    "field_n": field_n,
                    "n_sigma": result.n_sigma,
                    "defects": list(result.defects),
                    "i_rel_l2": mt.rel_l2(maps.intensity / scale, ref.intensity),
                    "residual_phase_rad_at_4mm": 2.0 * math.pi / CENTER_UM * 1e3 * 4.0**4 / (8.0 * f_mm**3),
                    "usage": {r["gate"]: r["usage"] for r in table},
                    "v_max": {r["gate"]: r["v_max"] for r in table},
                    "gamma_max": {r["gate"]: r["gamma_max"] for r in table},
                },
            )
        out.append(found)
        print(
            f"  floor {found['frame']} f={f_mm:g} cone={widths:g} field={field_n}: "
            + " ".join(f"{g[3:]}:{u:.3g}" for g, u in found["usage"].items() if g.startswith("I>=")),
            flush=True,
        )
    return {"cases": out, "profile": profile}


# --- the demodulation estimator --------------------------------------------------------------------------------------


def _demod_rows(maps: e2.Maps, ref: Reference, d_mm: float) -> list[dict[str, Any]]:
    background = maps.ia + maps.ib
    ref_background = ref.maps.arm_intensity[0] + ref.maps.arm_intensity[1]
    job = mt.fringe_period(maps.intensity, d_mm, d_mm, background)
    exact = mt.fringe_period(ref.intensity, d_mm, d_mm, ref_background)
    rows = []
    for width in DEMOD_WIDTHS:
        v_job = mt.demodulate(
            maps.intensity, d_mm, d_mm, (job.fx_per_mm, job.fy_per_mm), background, relative_width=width
        ).v_map
        v_exact = mt.demodulate(
            ref.intensity, d_mm, d_mm, (exact.fx_per_mm, exact.fy_per_mm), ref_background, relative_width=width
        ).v_map
        for frac in DEMOD_GATES:
            rows.append(
                {
                    "width": width,
                    "gate": frac,
                    "estimator_on_reference": mt.compare_v_pixels(v_exact, ref.v, ref.intensity, frac=frac).max_usage,
                    "job": mt.compare_v_pixels(v_job, ref.v, ref.intensity, frac=frac).max_usage,
                    "job_vs_reference": mt.compare_v_pixels(v_job, v_exact, ref.intensity, frac=frac).max_usage,
                }
            )
    return rows


def demod(ckpt: common.Checkpoint) -> dict[str, Any]:
    base = JobConfig(levels=e2.LEVELS_POINT, n_env=1, surface_model="straight", **GRIDS)
    frames = []
    for alpha, offset in DEMOD_FRAMES:
        key = {"rev": REV, "section": "demod", "frame": label(alpha, offset), "cfg": base.key()}
        found = ckpt.get(key)
        if found is None:
            scene = bs.s_t(alpha, offset)
            result = run_scene(scene, base)
            rows = _demod_rows(e2.Maps.of(result), Reference(scene, result.det.nx), result.det.dx)
            found = ckpt.put(key, {"frame": label(alpha, offset), "n_sigma": result.n_sigma, "rows": rows})
        frames.append(found)
        print(f"  demod {found['frame']}: {found['rows'][2]}", flush=True)
    full = replace(base, levels=e2.BRUTE_LEVELS, n_env=None)
    driver = []
    for alpha, offset in DEMOD_FRAMES:
        key = {"rev": REV, "section": "demod_driver", "frame": label(alpha, offset), "cfg": full.key()}
        found = ckpt.get(key)
        if found is None:
            scene = bs.s_t(alpha, offset)
            score = e2.score(run_scene(scene, full), scene, e2.reference_maps(scene))
            found = ckpt.put(key, {"frame": label(alpha, offset), **{k: score[k] for k in DEMOD_SCORES}})
        driver.append(found)
        print(f"  demod L0 {found}", flush=True)
    scene = bs.s_t(2.0, 6.0)
    planted = replace(full, n_sigma=DEMOD_PLANTED_N)
    key = {"rev": REV, "section": "demod", "planted": DEMOD_PLANTED_N, "cfg": planted.key()}
    control = ckpt.get(key)
    if control is None:
        result = run_scene(scene, planted)
        rows = _demod_rows(e2.Maps.of(result), Reference(scene, result.det.nx), result.det.dx)
        control = ckpt.put(key, {"frame": label(2.0, 6.0), "n_sigma": DEMOD_PLANTED_N, "rows": rows})
    print(f"  demod planted N = {DEMOD_PLANTED_N}: {control['rows'][2]}", flush=True)
    key = {"rev": REV, "section": "demod_driver", "planted": DEMOD_PLANTED_N, "cfg": planted.key()}
    score = ckpt.get(key)
    if score is None:
        whole = e2.score(run_scene(scene, planted), scene, e2.reference_maps(scene))
        score = ckpt.put(key, {k: whole[k] for k in DEMOD_SCORES})
    print(f"  demod L0 planted N = {DEMOD_PLANTED_N}: {score}", flush=True)
    return {"frames": frames, "planted": control, "driver_l0": driver, "driver_l0_planted": score}


# --- one setting for all frames -------------------------------------------------------------------------------------


def common_setting(ckpt: common.Checkpoint) -> dict[str, Any]:
    detail = e2.load_detail("S-T")
    if not detail["cases"]:
        raise SystemExit("S-T: no protocol yet: run e2_samples.py --scene S-T --accuracy first")
    finals = [c["final"] for c in detail["cases"]]
    field_n = max(f["field_n"] for f in finals)
    det_n = max(c["final_row"]["det_n"] for c in detail["cases"])
    nodes = [f["n_env"] for f in finals]
    n_env = None if any(n is None for n in nodes) else max(nodes)
    rows = []
    cases = {c.label: c for c in e2.scene_cases("S-T")}
    for entry in detail["cases"]:
        case = cases[entry["label"]]
        final = e2.config_from(entry["final"])
        levels = e2.BRUTE_LEVELS if n_env is None else e2.LEVELS_POINT
        config = replace(final, field_n=field_n, det_n=det_n, n_env=n_env, levels=levels)
        key = {"rev": REV, "section": "common", "case": case.label, "cfg": config.key()}
        found = ckpt.get(key)
        if found is None:
            reference = e2.reference_maps(case.scene)
            run = e2.run_case(case, config, reference, keep_maps=True)
            # The driver's base maps: from its checkpoint and map file, not computed again.
            _, base_maps = e2._base_run(common.checkpoint(EXP), "S-T", case, e2.config_from(entry["base"]), reference)
            found = ckpt.put(
                key,
                {
                    "label": case.label,
                    "change": e2.change_from(run.maps, base_maps),
                    "score": run.row["score"],
                    "defects": run.row["defects"],
                    "n_sigma": run.row["n_sigma"],
                    "n_nodes": run.row["n_nodes"],
                    "wall_s": run.row["wall_s"],
                    "seconds": run.row["seconds"],
                },
            )
        rows.append(found)
        print(f"  common {case.label}: {found['change']} wall {found['wall_s']:.1f} s", flush=True)
    return {"field_n": field_n, "det_n": det_n, "n_env": n_env, "rows": rows}


# --- the fold -------------------------------------------------------------------------------------------------------


def _row(rows: list[dict[str, Any]], gate: str) -> dict[str, Any]:
    return next(r for r in rows if r["gate"] == gate)


def _first_caught(rows: list[dict[str, Any]]) -> str:
    """The first threshold, from the brightest down, on which the V comparison goes over its tolerance."""
    return next((r["gate"] for r in rows if r["gate"].startswith("I>=") and r.get("usage", 0.0) > 1.0), "없음")


def _lowest_correct(extra: dict[str, Any], variant: str) -> tuple[float, str, float]:
    """The lowest threshold with this variant inside the tolerance on every frame: threshold, worst frame, its usage."""
    chosen = [g for g in extra["gates"] if g["variant"] == variant]
    found = (THRESHOLDS[0], "", 0.0)
    for t in THRESHOLDS:
        usage, frame = max((_row(g["rows"], f"I>={t:g}")["usage"], g["frame"]) for g in chosen)
        if usage > 1.0:
            break
        found = (t, frame, usage)
    return found


def _note_straddle(by: dict[tuple[str, str], dict[str, Any]], extra: dict[str, Any]) -> list[str]:
    frame = label(2.0, 33.0)
    good, n21 = by[(frame, "rule")], by[(frame, "n21")]
    lit, dim, kept = _row(good["rows"], "I>=0.1"), _row(good["rows"], "I>=0.001"), _row(good["rows"], "not_blanked")
    n21_lit, n21_dim = _row(n21["rows"], "I>=0.1"), _row(n21["rows"], "I>=0.001")
    near, cone = _row(good["rows"], "I>=0.0001"), _row(good["rows"], STRADDLE_GATE)
    n21_near, n21_cone = _row(n21["rows"], "I>=0.0001"), _row(n21["rows"], STRADDLE_GATE)
    every, n21_every = _row(good["rows"], "I>=0"), _row(n21["rows"], "I>=0")
    deep, deeper = _row(good["rows"], "I>=1e-10"), _row(good["rows"], "I>=1e-11")
    floors = {(f["frame"], f["f_mm"], f["cone_widths"]): f for f in extra["floor"]["cases"]}
    wide = floors[(frame, 100.0, 4.0)]["v_max"]["I>=0"]
    far = floors[(frame, 800.0, 4.0)]["v_max"]["I>=0"]
    return [
        f"S-T 추가, 창 걸침 프레임(66 ± 24 µm): 세기 ≥ 10 % 픽셀 {lit['n']}개 중 {lit['n_blank']}개, "
        f"1e-3 픽셀 {dim['n']}개 중 {dim['n_blank']}개가 창으로 V = 0이다. "
        f"창 안 픽셀의 최대 세기는 {kept['i_max_of_peak']:.2e}다. 이 두 문턱은 표본을 시험하지 못한다: "
        f"고정 N = 21도 V {n21_lit['v_max']:.3g}, {n21_dim['v_max']:.3g}로 통과한다.",
        f"S-T 추가, 같은 프레임의 창 안 픽셀: 세기 ≥ 1e-4에서 규칙 N = {good['n_sigma']}은 V {near['v_max']:.2e}, "
        f"|γ| {near['gamma_max']:.2e}; 고정 N = 21은 V {n21_near['v_max']:.3f}, |γ| {n21_near['gamma_max']:.3f}. "
        "판정 문턱 세기 ≥ 1e-8(광원 원뿔 3θ의 끝 e^-18 = 1.5e-8, "
        f"OPD {cone['opd_um'][0]:.1f}~{cone['opd_um'][1]:.1f} µm)에서 규칙 N은 V {cone['v_max']:.2e}, "
        f"N = 21은 V {n21_cone['v_max']:.3f}. 더 어두우면 규칙 N도 V {deep['v_max']:.2e}(1e-10), "
        f"{deeper['v_max']:.3f}(1e-11), 전 픽셀 {every['v_max']:.3f}(세기 {every['worst']['i_of_peak']:.1e}; "
        f"N = 21은 {n21_every['v_max']:.3f})로 0.02를 넘는다. 전 픽셀 값은 원뿔을 4θ로 넓히면 {wide:.3f}, "
        f"잔차 위상까지 줄여도(f = 800 mm) {far:.3f}로 남는다. 표본과 무관하며 복소 단정도 필드의 바닥으로 본다. "
        "lead 결정: 이 프레임은 세기 ≥ 1e-8로 판정한다. 세기 ≥ 10 %와 1e-3은 전부 창 밖이라 시험이 되지 않는다.",
    ]


def _note_missed(by: dict[tuple[str, str], dict[str, Any]], extra: dict[str, Any]) -> str:
    """What the 10 % gate of plan line 664 lets through, in one place."""
    planted_lit = [_row(g["rows"], "I>=0.1")["usage"] for (_, v), g in by.items() if v == "d_max_center"]
    good_lit = [_row(g["rows"], "I>=0.1")["usage"] for (_, v), g in by.items() if v == "rule"]
    frame = label(2.0, 6.0)
    planted, good = by[(frame, "d_max_center")], by[(frame, "rule")]
    at_3, at_6 = _row(planted["rows"], "I>=0.001"), _row(planted["rows"], "I>=1e-06")
    straddle = by[(label(2.0, 33.0), "n21")]
    near = _row(straddle["rows"], "I>=0.0001")
    bright = by[(label(2.0, 23.9), "n21")]
    bright_good = by[(label(2.0, 23.9), "rule")]
    ladders = ", ".join(f"{r['n_rule']} → {r['lowest_n_passing']['I>=0.1']}" for r in extra["ladder"])
    return (
        "S-T 추가, 세기 ≥ 10 % 문턱이 놓치는 것. "
        f"(1) 프레임 중심 D_max 심은 결함: 모든 프레임에서 통과한다(최대 사용률 {max(planted_lit):.3f}, "
        f"맞는 작업 {max(good_lit):.3f}). α = 2, 중심 12 µm에서 N은 {good['n_sigma']} → {planted['n_sigma']}이고 "
        f"V 오차는 세기 1e-3 픽셀에서 {at_3['v_err']:.3f}(사용률 {at_3['usage']:.2f}, 초과 {at_3['n_over']}픽셀, "
        f"빔 전력의 {at_3['power_over']:.1e}), 1e-6에서 {at_6['v_err']:.3f}인데 영상은 최대 "
        f"{planted['i_change_of_peak']:.1e}·I_max만 바뀐다. "
        f"(2) 창 걸침 프레임의 고정 N = 21: 통과한다. 세기 {near['worst']['i_of_peak']:.2e} 픽셀에서 "
        f"V {near['worst']['v']:.3f}, |γ| {near['worst']['gamma']:.3f}, 초과 픽셀의 빔 전력 {near['power_over']:.1e}, "
        f"영상 변화 {straddle['i_change_of_peak']:.1e}·I_max. "
        f"(3) N_σ 자체: 규칙에서 낮추면 이 문턱은 {ladders}까지 받아들인다. "
        f"잡는 것: 프레임 중심 49 µm의 고정 N = 21(사용률 {_row(bright['rows'], 'I>=0.1')['usage']:.0f}, "
        f"규칙 N {_row(bright_good['rows'], 'I>=0.1')['usage']:.3f}, 영상 변화 {bright['i_change_of_peak']:.2f}·I_max)."
    )


def _note_candidates(by: dict[tuple[str, str], dict[str, Any]]) -> str:
    """Lower thresholds against the correct job and the three plants. Plan line 664 stays as it is."""
    rows = []
    for t in CANDIDATE_GATES:
        gate = f"I>={t:g}"
        l0 = max(_row(g["rows"], gate)["usage"] for (_, v), g in by.items() if v == "rule")
        l1 = max(_row(g["rows"], gate)["usage"] for (_, v), g in by.items() if v == "l1_l3")
        plants = (
            _row(by[(label(2.0, 0.0), "d_max_center")]["rows"], gate)["usage"],
            _row(by[(label(2.0, 6.0), "d_max_center")]["rows"], gate)["usage"],
            _row(by[(label(2.0, 33.0), "n21")]["rows"], gate)["usage"],
        )
        rows.append(
            f"문턱 {t:g}: 맞는 작업 최악 L0 {l0:.3f}, L1 + L3 {l1:.3f}; 심은 결함 α = 2 중심 0 {plants[0]:.3g}, "
            f"중심 12 {plants[1]:.3g}, 창 걸침 N = 21 {plants[2]:.3g}"
        )
    return (
        "S-T 추가, G0 안건(계획의 약점): lead 결정으로 판정 문턱은 계획 664행대로 세기 ≥ 10 %다. "
        "이 문턱은 심은 결함 둘을 놓친다. 문턱별 값: " + "; ".join(rows) + ". AC-33의 문턱을 바꿀지는 G0가 정한다."
    )


def _note_rule(by: dict[tuple[str, str], dict[str, Any]], extra: dict[str, Any]) -> str:
    rows = [by[(label(*f), "rule")] for f in FRAMES]
    per_frame = ", ".join(f"{g['n_sigma_rule']}(D_max {g['d_max_um']:.1f})" for g in rows)
    centres = [(c["d_g_um"], {r["gate"]: r for r in c["rows"]}) for c in extra["centres"]]
    blanks = ", ".join(f"{d:.0f}: {r['I>=0.1']['n_blank'] / r['I>=0.1']['n']:.0%}" for d, r in centres)
    lit = max(r["I>=0.1"]["usage"] for _, r in centres)
    dim = max(r["I>=0.001"]["usage"] for _, r in centres)
    tilted = by[(label(2.0, 0.0), "rule")]
    return (
        f"S-T 추가, 규칙의 N_σ: {per_frame}. 계획 241행의 N = 21(D_max 24)과 48(D_max 90)과 다르다: "
        f"α = 2의 D_max는 주광선 OPD {tilted['d_g_um']:.1f} µm와 빔 이동 때문에 {tilted['d_max_um']:.1f} µm이고, "
        f"창 상한(F32)이 D_max를 {rows[-1]['window_um']:.2f} µm로 묶는다. α = 2에서 프레임 중심을 옮겨 본 확인 범위: "
        f"세기 ≥ 10 % 사용률 최대 {lit:.3f}, 1e-3 {dim:.3f}. "
        f"세기 ≥ 10 % 픽셀 중 창이 지운 비율(중심 µm: 비율): {blanks}."
    )


def _note_planted(by: dict[tuple[str, str], dict[str, Any]]) -> str:
    rows = []
    for frame in (label(*f) for f in FRAMES):
        planted, good = by[(frame, "d_max_center")], by[(frame, "rule")]
        caught = _first_caught(planted["rows"])
        one, low = _row(planted["rows"], "I>=0.1"), _row(planted["rows"], "I>=0.001")
        at_caught = f"{_row(good['rows'], caught)['usage']:.3f}" if caught != "없음" else "-"
        rows.append(
            f"{frame}: N {planted['n_sigma']}/{good['n_sigma']}, 10 % 사용률 {one['usage']:.3f}, "
            f"1e-3 {low['usage']:.2f}, 처음 잡는 문턱 {caught}(규칙 N은 거기서 {at_caught}), "
            f"1e-3에서 초과 픽셀 {low['n_over']}개, 빔 전력의 {low['power_over']:.1e}, "
            f"세기 변화 최대 {planted['i_change_of_peak']:.1e}·I_max"
        )
    return "S-T 추가, 프레임 중심 D_max 심은 결함을 세기 ≥ 10 % 문턱이 놓치는 정도: " + "; ".join(rows) + "."


def _note_floor(extra: dict[str, Any]) -> str:
    floors = {(f["frame"], f["f_mm"], f["cone_widths"], f["field_n"]): f for f in extra["floor"]["cases"]}
    profile = "; ".join(
        f"r = {r['r_mm']:.1f} mm: 측정 {r['measured']:+.4f}, 예측 {r['predicted']:+.4f}, "
        f"위상 뺀 예측 {r['predicted_without_phase']:+.4f}"
        for r in extra["floor"]["profile"]
    )
    frame = label(2.0, 6.0)
    usage = {f: floors[(frame, f, 3.0, 128)]["usage"] for f in (100.0, 200.0, 400.0, 800.0)}
    by_f = "; ".join(f"f = {f:g}: 1e-3 {u['I>=0.001']:.3f}, 1e-5 {u['I>=1e-05']:.3f}" for f, u in usage.items())
    i_rel = ", ".join(f"{floors[(frame, f, 3.0, 128)]['i_rel_l2']:.1e}" for f in usage)
    grid = floors[(frame, 100.0, 3.0, 256)]["usage"]
    wide = floors[(frame, 100.0, 4.0, 128)]["usage"]
    phase = floors[(frame, 100.0, 3.0, 128)]["residual_phase_rad_at_4mm"]
    return (
        "S-T 추가, 맞는 작업이 어두운 픽셀에서 조밀 기준을 벗어나는 원인은 표본도 격자도 아니다. "
        f"α = 2, 중심 12 µm에서 빔(w 2 mm)을 두고 시준기 f만 바꾸면 사용률은 {by_f}, 세기 rel L2는 {i_rel}. "
        f"필드 256²은 1e-3 {grid['I>=0.001']:.3f}로 그대로다. f⁻³을 따르는 항은 근축 렌즈 위상 exp(+i k r²/2f)와 "
        f"정확한 구면 입력의 잔차 k·r⁴/(8f³)(f = 100 mm, r = 4 mm에서 {phase:.2f} rad)이고 "
        f"조밀 기준의 평행 Gaussian에는 없다. α = 0 팔의 ln(I_작업/I_기준)으로 확인: {profile}. "
        "세기 1e-7 아래는 광원 원뿔이 정한다: "
        f"1e-8에서 3θ {usage[100.0]['I>=1e-08']:.2f}, 4θ {wide['I>=1e-08']:.2f}. "
        "v1.1의 모델 차이로 측정만 했고 P0에서 고치지 않았다."
    )


def _note_forbidden(rows: dict[str, Any]) -> str:
    hermite = ", ".join(
        f"N = {r['n']} {r['in_lambda']['max_gamma_to_60um']:.3f}({r['in_lambda']['at_um']:.1f} µm)"
        for r in rows["gauss_hermite"]
    )
    trapezoid = rows["rule_trapezoid"]
    return (
        f"S-T 추가, 금지 구적 재측정(계획 654): 분위수 n = 9는 반폭 지점({rows['at_um']:.3f} µm)에서 "
        f"|γ| {rows['quantile_n9_at_half_fwhm']:.4f}, 조밀 FT {rows['dense_at_half_fwhm']:.4f}. "
        f"Gauss-Hermite(λ 변수)의 3Δ_FWHM 밖 최대 |γ|: {hermite}, 참값 ≤ {max(rows['dense_gamma_at'].values()):.1e}. "
        f"규칙 사다리꼴 N = {trapezoid['n']}은 창 끝까지 {trapezoid['max_gamma_in_range']:.1e}. "
        f"Δ_FWHM 닫힌식 {rows['delta_fwhm_closed_um']:.3f} µm, 조밀 FT {rows['delta_fwhm_dense_um']:.3f} µm."
    )


def _demod_at(rows: list[dict[str, Any]], width: float, gate: float) -> dict[str, Any]:
    return next(r for r in rows if r["width"] == width and r["gate"] == gate)


def _note_demod(extra: dict[str, Any], detail: dict[str, Any]) -> str:
    frames = extra["demod"]["frames"]
    scores = [(c["final_row"]["score"], c["label"]) for c in detail["cases"]]
    scored = [(s, name) for s, name in scores if "v_demod_usage" in s]
    gate, gate_case = max(((s["v_demod_usage"], name) for s, name in scored), default=(0.0, ""))
    bias, bias_case = max(((s["v_demod_bias_usage"], name) for s, name in scored), default=(0.0, ""))
    absolute = max((s["v_demod_abs_usage"] for s, _ in scored), default=0.0)
    full = ", ".join(
        f"{r['frame']} {r['v_demod_usage']:.3f}(편향 {r['v_demod_bias_usage']:.2f})"
        for r in extra["demod"]["driver_l0"]
    )
    full_planted = extra["demod"]["driver_l0_planted"]["v_demod_usage"]
    worst = {
        width: {
            kind: max(_demod_at(f["rows"], width, 0.1)[kind] for f in frames)
            for kind in ("estimator_on_reference", "job", "job_vs_reference")
        }
        for width in DEMOD_WIDTHS
    }
    planted = _demod_at(extra["demod"]["planted"]["rows"], DEMOD_WIDTHS[0], 0.1)
    by_width = "; ".join(
        f"폭 {w:g}: 추정기 자체 {u['estimator_on_reference']:.2f}, 작업 {u['job']:.2f}, "
        f"같은 추정기로 작업 vs 기준 {u['job_vs_reference']:.3f}"
        for w, u in worst.items()
    )
    return (
        "S-T 추가, 복조 V(lead 결정): 판정은 같은 추정기로 작업 vs 기준이다(v_demod_usage). "
        f"최종 조합 최악 {gate:.3f}({gate_case}). 정확한 지도 대비 값은 추정기의 편향이라 판정에 넣지 않고 "
        f"이 폭 표와 함께 G0와 M1로 넘긴다: 편향 최악 {bias:.2f}({bias_case}), 작업 {absolute:.2f}. "
        f"같은 비교를 L0로: {full}. 전 픽셀, 세기 ≥ 10 %, 프레임 최악 사용률, L1 + L3: {by_width}. "
        f"대조: N = {DEMOD_PLANTED_N} 심은 결함은 같은 추정기로 작업 vs 기준 {planted['job_vs_reference']:.2f}"
        f"(드라이버 점수 {full_planted:.2f}). 허용치(0.02·max(V, 0.2))는 바꾸지 않았다."
    )


def notes_of(extra: dict[str, Any], detail: dict[str, Any]) -> list[str]:
    """What this scene's numbers say; every number comes from ``extra`` and the driver's detail."""
    by = {(g["frame"], g["variant"]): g for g in extra["gates"]}
    controls = {c["name"]: c["observed"] for c in detail.get("negatives", [])}
    notes = [
        "S-T 추가, AC-33 대조 'V ≥ 0.9'는 |γ|로만 성립한다: "
        f"{controls.get('고정 N = 21', '')}. {controls.get('고정 N = 21, 중심 49 µm', '')}. "
        "두 빔이 어긋나 V = |γ|·2√(I_aI_b)/(I_a + I_b)이다. 계획의 문구는 바꾸지 않았다(G0 보고 사항).",
        _note_missed(by, extra),
        *_note_straddle(by, extra),
        _note_candidates(by),
        _note_planted(by),
    ]
    ladders = "; ".join(
        f"{row['frame']}: 규칙 {row['n_rule']}, "
        + ", ".join(f"{g} → {n}" for g, n in row["lowest_n_passing"].items() if g.startswith("I>="))
        for row in extra["ladder"]
    )
    notes.append(f"S-T 추가, 문턱별로 받아들이는 최저 N_σ(규칙에서 한 칸씩 낮춤): {ladders}.")
    t_rule, frame_rule, usage_rule = _lowest_correct(extra, "rule")
    t_l1, frame_l1, usage_l1 = _lowest_correct(extra, "l1_l3")
    notes.append(
        "S-T 추가, 맞는 작업이 모든 프레임에서 허용치 안인 최저 문턱: "
        f"L0 {t_rule:g}(최악 {frame_rule}, {usage_rule:.3f}), L1 + L3 {t_l1:g}(최악 {frame_l1}, {usage_l1:.3f}). "
        "드라이버의 V 사용률은 64² 표본 점 값이고, 여기 표는 512² 전 픽셀 값이다."
    )
    notes.append(_note_rule(by, extra))
    notes.append(_note_floor(extra))
    notes.append(_note_demod(extra, detail))
    notes.append(_note_forbidden(extra["forbidden"]))
    one = extra["common"]
    notes.append(
        f"S-T 추가, 한 설정으로 전 프레임(필드 {one['field_n']}², 검출 {one['det_n']}², N_env {one['n_env']}, "
        f"규칙의 N_σ): 기준점 대비 |I| rel L2 최대 {max(r['change']['i_rel_l2'] for r in one['rows']):.1e}, "
        f"V 사용률 최대 {max(r['change']['v_usage'] for r in one['rows']):.3f}, "
        f"잠정 시간 최대 {max(r['wall_s'] for r in one['rows']):.2f} s. "
        "128²과 N_env = 1은 사다리 바닥이라 더 낮은 값은 시험하지 않았다."
    )
    cases = detail["cases"]
    changes = [r for c in cases for r in c.get("table", []) if r.get("factor") == "det_n" and "change" in r]
    if changes:
        worst = max(r["change"]["i_rel_l2"] for r in changes)
        moved = [f"{c['label']} → {c['final_row']['det_n']}²" for c in cases if c["final_row"]["det_n"] != 256]
        notes.append(
            f"S-T 추가, 검출 격자 사다리의 변화(최대 |I| rel L2 {worst:.1e})는 같은 점을 같은 필드로 평가한 값이라 "
            "시험이 아니고, 이 값으로는 격자를 정하지 못한다. 256²은 사다리 바닥이고, "
            f"정하는 것은 Nyquist 승격({', '.join(moved)})과 복조 V다."
        )
    for scan in detail.get("scans", []):
        if scan.get("kind") == "s_t_envelope":
            far = ", ".join(f"{k}×: {float(v):.2e}" for k, v in scan["far_v"].items())
            notes.append(f"S-T 추가, 원거리 V: {far}. 정확히 0인 프레임은 창이 지운 것으로 창의 시험이다(계획 653).")
    if detail.get("direct"):
        replays = sorted({r["n_replays"] for r in detail["direct"]})
        notes.append(
            "S-T 추가, 직접 측정 라벨 225×3×2와 45×21×2는 이 장면이 점 광원이라 실제로는 1×3×2와 1×21×2다"
            f"(replay 수 {replays}). 발광점 합의 직접 측정은 S-TS의 몫이다."
        )
    return notes


def fold(extra: dict[str, Any]) -> None:
    """The straddling frame's criterion and control, the demodulation gate's control and the notes, into the result."""
    prior = common.read_result(EXP)
    if prior is None:
        raise SystemExit("S-T: no result yet: run the driver first")
    detail = e2.load_detail("S-T")
    by = {(g["frame"], g["variant"]): g for g in extra["gates"]}
    straddle = label(2.0, 33.0)
    cone = _row(by[(straddle, "rule")]["rows"], STRADDLE_GATE)
    n21_cone = _row(by[(straddle, "n21")]["rows"], STRADDLE_GATE)
    n21_lit = _row(by[(straddle, "n21")]["rows"], "I>=0.1")
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    criteria = [common.Criterion(**{k: c[k] for k in fields}) for c in prior["criteria"] if c["name"] != STRADDLE_NAME]
    criteria.append(
        common.Criterion(
            STRADDLE_NAME,
            cone["v_max"],
            LIMIT_STRADDLE_V,
            "<=",
            case="66 ± 24 µm, 규칙 N, 세기 ≥ 1e-8",
            note=f"창 안 픽셀 {cone['n'] - cone['n_blank']}개. 세기 ≥ 10 %는 전부 창 밖이라 시험이 안 된다(notes_ko)",
        )
    )
    planted = _demod_at(extra["demod"]["planted"]["rows"], DEMOD_WIDTHS[0], 0.1)
    controls = [c for c in prior["negative_controls"] if c["name"] not in (STRADDLE_CONTROL, DEMOD_CONTROL)]
    controls.append(
        {
            "name": DEMOD_CONTROL,
            "expected": "드라이버의 복조 V 판정이 잡힌다: 규칙 N = 26의 절반쯤인 N = 14에서 사용률 > 1",
            "observed": f"사용률 {planted['job_vs_reference']:.2f}",
            "ok": bool(planted["job_vs_reference"] > 1.0),
        }
    )
    controls.append(
        {
            "name": STRADDLE_CONTROL,
            "expected": "세기 ≥ 1e-8 픽셀에서 V > 0.02. 세기 ≥ 10 % 문턱은 창 때문에 V = 0이라 놓친다",
            "observed": (
                f"세기 ≥ 1e-8: V 최대 {n21_cone['v_max']:.3f}, |γ| 최대 {n21_cone['gamma_max']:.3f}; "
                f"세기 ≥ 10 %: V 최대 {n21_lit['v_max']:.3g}"
            ),
            "ok": bool(n21_cone["v_max"] > LIMIT_STRADDLE_V),
        }
    )
    rule_rows = [g for g in extra["gates"] if g["variant"] == "rule"]
    checked = dict(prior.get("checked_range", {}))
    checked.update(
        {
            "n_sigma_rule": sorted({g["n_sigma_rule"] for g in rule_rows}),
            "d_max_um": [min(g["d_max_um"] for g in rule_rows), max(g["d_max_um"] for g in rule_rows)],
            "centre_offset_um": [CENTRE_OFFSETS_UM[0], CENTRE_OFFSETS_UM[-1]],
            "intensity_gates": [THRESHOLDS[0], THRESHOLDS[-2]],
            "not_checked": (
                "530/30 nm 밖의 대역, 유리 분산(S-D), 렌즈 팔(S-L), 발광면(S-TS). "
                "필드 128² 미만, 검출 256² 미만은 사다리 밖."
            ),
        }
    )
    notes = [n for n in prior["notes_ko"] if not n.startswith("S-T 추가")]
    notes.extend(notes_of(extra, detail))
    common.write_result(
        EXP,
        prior["verdict"],
        prior["summary_ko"],
        criteria,
        recovery=prior.get("recovery", []),
        proposals={
            **prior.get("proposals", {}),
            **{f"ac38.S-T.common.{k}": extra["common"][k] for k in ("field_n", "det_n", "n_env")},
        },
        negative_controls=controls,
        checked_range=checked,
        timing=prior["timing"],
        params=prior.get("params", {}),
        notes_ko=notes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sections = ("forbidden", "gates", "ladder", "centres", "floor", "demod", "common")
    parser.add_argument("--only", nargs="+", choices=sections)
    args = parser.parse_args(argv)
    chosen = args.only or sections
    ckpt = common.checkpoint(EXTRA)
    path = common.results_dir() / f"{EXTRA}.detail.json"
    extra: dict[str, Any] = {}
    if path.is_file():
        extra = json.loads(path.read_text(encoding="utf-8"))
    with common.cpu_slots(1):
        if "forbidden" in chosen:
            extra["forbidden"] = forbidden()
            print(f"  forbidden: {extra['forbidden']}", flush=True)
        if "gates" in chosen:
            extra["gates"] = gates(ckpt)
        if "ladder" in chosen:
            extra["ladder"] = ladder(ckpt)
        if "centres" in chosen:
            extra["centres"] = centres(ckpt)
        if "floor" in chosen:
            extra["floor"] = floor(ckpt)
        if "demod" in chosen:
            extra["demod"] = demod(ckpt)
        if "common" in chosen:
            extra["common"] = common_setting(ckpt)
    common.write_detail(EXTRA, extra)
    if args.only is None:
        fold(extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
