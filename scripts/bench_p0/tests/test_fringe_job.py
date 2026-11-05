"""Tests of the fringe job, its levels and its references (lane sheet p0-samples; plan §3.3, §6, E2).

Run: ``uv run pytest scripts/bench_p0/tests/test_fringe_job.py -n 1``. Grids are the smallest that still hold the rules,
so the numbers here are bounds on the machinery, not the protocol's results (``e2_samples.py``). Every level has a
planted defect that a comparison catches. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from types import SimpleNamespace

import common
import e2_samples as e2
import numpy as np
import pytest
from proto import accel
from proto import compose as cmp
from proto import metrics as mt
from proto import references as rf
from proto.bridge import emitter_input, pipeline, run_arm
from proto.fringe_job import (
    GridRuleViolation,
    JobConfig,
    arm_coefficient,
    detector_of,
    l5_validity,
    plan_job,
    run_scene,
)
from proto.scene_path import arm_path, scene_led

from optray.contracts.wave_types import GridSpec
from tests.data import bench_scenes as bs

BRUTE = frozenset({"L2", "L4"})
L1_RAW = frozenset({"L1", "L2", "L3", "L4"})
L1_PRIME = frozenset({"L1", "L1p", "L2", "L3", "L4"})
FAST = {"surface_model": "straight"}
REF_N = 32


def _v_map(result) -> np.ndarray:
    return mt.v_map_from_mutual(result.mutual[(0, 1)], *result.arm_intensity)


def _usage(result, reference: rf.ReferenceMaps, frac: float = 0.1) -> float:
    s = result.det.nx // reference.mutual.shape[0]
    return mt.compare_v_pixels(_v_map(result)[::s, ::s], reference.v_map, reference.intensity, frac=frac).max_usage


def _i_rel(result, reference: rf.ReferenceMaps) -> float:
    s = result.det.nx // reference.mutual.shape[0]
    image = result.intensity[::s, ::s]
    target = reference.intensity
    return mt.rel_l2(image * float(np.sum(target * target) / np.sum(image * target)), target)


def _at_opd(result, scene, opd_um: float) -> tuple[float, float]:
    """``(V, |γ|)`` at the brightest pixel of that OPD."""
    model = rf.UnfoldedScene(scene)
    points, _ = model.detector_points(result.det.nx)
    miss = np.abs(model.opd_um(points) - opd_um)
    near = miss <= float(miss.min()) + 1e-6
    index = np.unravel_index(int(np.argmax(np.where(near, sum(result.arm_intensity), -1.0))), miss.shape)
    ia, ib = (float(a[index]) for a in result.arm_intensity)
    return float(_v_map(result)[index]), abs(complex(result.mutual[(0, 1)][index])) / math.sqrt(ia * ib)


# --- references -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("d_um", "opd_um", "plan"),
    [(0.0, 0.0, 1.0), (0.0, 4.0, 0.5222), (133.0, 4.0, 0.3319), (400.0, 4.0, 0.1105), (1391.0, 0.0, 0.0395)],
)
def test_reference_reproduces_the_s_ts_table(d_um: float, opd_um: float, plan: float) -> None:
    """Plan §6.4b's table, small to large shear. The table is the plan's; the integral is this module's."""
    assert rf.v_shear(d_um, opd_um, 0.2, 100.0, 0.53, 0.03) == pytest.approx(plan, abs=1e-3)


def test_reference_has_the_half_integer_sinc_and_the_even_opd() -> None:
    for u, plan in ((2.5, 0.1273), (5.5, 0.0579), (10.5, 0.0303), (30.5, 0.0104), (41.5, 0.0077)):
        d_um = u * 0.53 * 100.0 / 1.0
        assert rf.v_sinc(u) == pytest.approx(plan, abs=1e-4)
        assert rf.v_shear(d_um, 0.0, 1.0, 100.0, 0.53) == pytest.approx(plan, abs=2e-4)
    assert rf.v_shear(0.0, 1200.0, 2.0, 50.0, 0.53) == pytest.approx(0.6854, abs=2e-4)  # F30


def test_reference_coherence_and_dispersion_reproduce_the_plan() -> None:
    """§6.3 and the §6.5 table, in the single-pass form: a planted wrong index moves the peak past the tolerance."""
    assert rf.closed_form_fwhm(0.53, 0.03) == pytest.approx(8.264, rel=1e-3)  # 8.2569: the plan's 0.8825 λ²/Δλ is near
    assert rf.coherence_fwhm(0.53, 0.03) == pytest.approx(8.264, rel=4e-3)
    table = {
        1.0: (549.3, 1.162, 0.928),
        2.0: (1098.5, 1.549, 0.803),
        5.0: (2746.3, 3.123, 0.566),
        10.0: (5492.6, 6.0, 0.408),
    }
    for length, (peak, width, top) in table.items():
        ref = rf.dispersion_reference(length, 0.53, 0.03)
        assert ref.delta_peak_closed_um == pytest.approx(peak, abs=0.2)  # the plan's table is the closed form
        assert ref.delta_peak_um == pytest.approx(peak, abs=0.13 * length)  # the third order moves the dense FT's peak
        assert ref.width_ratio == pytest.approx(width, rel=0.02)
        assert ref.v_peak == pytest.approx(top, rel=0.02)
    rf.GLASS_INDEX["planted"] = lambda lam: rf.nbk7(lam) + 0.001
    try:
        planted = rf.dispersion_reference(2.0, 0.53, 0.03, glass="planted")
    finally:
        del rf.GLASS_INDEX["planted"]
    assert abs(planted.delta_peak_um - 1098.5) > 1.0


def test_unfolded_model_keeps_the_scene_relations() -> None:
    """§6.4a: M_A +x by d gives shear d and OPD d; §6.4b: OPD = d − 2Δ_t with the same shear (F23, F40)."""
    d, opd = rf.UnfoldedScene(bs.s_s(132.5)).shear_opd_um()
    assert abs(d) == pytest.approx(132.5, abs=1e-9)
    assert opd == pytest.approx(132.5, abs=1e-9)
    d, opd = rf.UnfoldedScene(bs.s_ts(400.0, bs.delta_t_for_opd_mm(4.0, 400.0))).shear_opd_um()
    assert abs(d) == pytest.approx(400.0, abs=1e-9)
    assert opd == pytest.approx(4.0, abs=1e-9)
    tilted = rf.UnfoldedScene(bs.s_t(2.0))
    points, _ = tilted.detector_points(4)  # corners at −6 and +3 mm: 9 mm at 2α
    assert float(np.ptp(tilted.opd_um(points))) == pytest.approx(9.0 * 4.0, rel=1e-3)  # §6.3: ±24 µm over ±6 mm


def test_reference_refuses_what_it_does_not_model() -> None:
    with pytest.raises(ValueError, match="collimator"):
        rf.UnfoldedScene(bs.s_mich_l(1.0))
    moved = bs.s_t()
    moved = replace(moved, source=replace(moved.source, position=(0.0, 0.0, -140.0)))
    with pytest.raises(ValueError, match="before a lens"):
        rf.UnfoldedScene(moved)


# --- sign and the phase of an emitter -------------------------------------------------------------------------------


def test_a_converging_lens_focuses_at_plus_f() -> None:
    """Preamble: a converging f = 100 mm lens focuses at +100 mm, here through the job's own path and detector."""
    widths = {}
    for length in (90.0, 100.0, 110.0):
        scene = bs.Scene(
            "sign",
            {},
            (bs.Part("L", "lens_ideal", (0.0, 0.0, 0.0), bs.Z, 20.0, {"f_mm": 100.0}),),
            bs.Source("laser", (0.0, 0.0, -50.0), bs.Z, bs.X, bs.HENE_UM, 1.0),
            (bs.Detector("D", (0.0, 0.0, length), (0.0, 0.0, -1.0), bs.X, 0.5, 128),),
            256,
            (bs.Arm("D", ("D",), ("L:P", "D")),),
            ("intensity",),
        )
        result = run_scene(scene, JobConfig(field_n=256, det_n=128))
        image = result.intensity
        widths[length] = float(image.sum() / image.max())
    assert widths[100.0] < widths[90.0] and widths[100.0] < widths[110.0]


def test_tau_has_the_sign_and_the_size_of_the_replayed_phase() -> None:
    """``û_e/û_0 ≈ exp(−i2πσ τ)``: L1′ rests on this. The opposite sign is a planted defect and misses by far."""
    scene = bs.s_ts(133.0)
    arm = scene.arms_at(scene.detector.id)[0]
    path = arm_path(scene, arm)
    led = scene_led(scene, path)
    grid = GridSpec(n=128, preview_n=128, n_max=128)
    wl = scene.source.wl_um
    plane = pipeline(path, grid, "thin").input_plane()
    built = run_arm(path, grid, "thin", input_field=emitter_input(path, plane, led, wl, (0.0, 0.0), path.source.na))
    rays = accel.EmitterRays(path, built.field_path, built.opl_mm, scene.source.theta_rad)
    xy = (0.1, -0.06)
    fit = rays.fit(np.array([xy]))
    assert fit.residual_um < 0.01
    out = built.cache.replay(emitter_input(path, plane, led, wl, xy, path.source.na)[0], built.s_mm)
    nx = out.u.shape[0]
    axis = (np.arange(nx) - nx // 2) * out.dx
    tau = accel.tau_values(fit.coeffs[0], axis[None, :], axis[:, None])
    ratio = np.asarray(out.u, np.complex128) * np.conj(np.asarray(built.field_path.u, np.complex128))
    lit = np.abs(ratio) >= 0.05 * float(np.abs(ratio).max())
    right = ratio[lit] * np.exp(2j * np.pi / wl * tau[lit])
    wrong = ratio[lit] * np.exp(-2j * np.pi / wl * tau[lit])

    def spread(values: np.ndarray) -> float:
        return float(np.std(np.angle(values * np.conj(np.sum(values)))))

    assert spread(right) < 0.02
    assert spread(wrong) > 0.5


# --- the job against the dense reference ----------------------------------------------------------------------------


def test_temporal_frame_against_the_dense_ft() -> None:
    """S-T at α = 2 mrad, the §6.3 pixel comparison. Field 128² is low; the numbers hold anyway."""
    scene = bs.s_t(2.0)
    result = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, **FAST))
    reference = rf.UnfoldedScene(scene).pixel_maps(REF_N)
    assert result.m == (1, 1)
    assert not result.defects
    assert _usage(result, reference) < 0.2
    assert _i_rel(result, reference) < 2e-3
    s = result.det.nx // REF_N
    image, target = result.arm_intensity[0][::s, ::s], reference.arm_intensity[0]
    scale = float(np.sum(image * target) / np.sum(target * target))
    assert mt.rel_l2(result.mutual[(0, 1)][::s, ::s], scale * reference.mutual) < 5e-3


def test_window_straddling_frame_and_its_negative_controls() -> None:
    """§6.3: 66 ± 24 µm is zero through the rule. A fixed N = 21 brings |γ| ≈ 1 back at 49 µm, N = 35 at 83.3 µm once
    the window that would have hidden it is off (F17a). V itself is 0.49 |γ| at those pixels, the tilted arm's beam
    being 0.6 mm off; with the frame's centre at 49 µm it is V ≈ 1 on the bright pixels."""
    scene = bs.s_t(2.0, 33.0)
    good = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, **FAST))
    assert good.n_sigma == good.n_sigma_rule
    beams = good.arm_intensity[0] + good.arm_intensity[1]
    assert float(np.max(_v_map(good)[beams >= 0.1 * float(beams.max())])) <= 0.02
    n21 = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, n_sigma=21, **FAST))
    v, gamma = _at_opd(n21, scene, 49.0)
    assert gamma >= 0.9
    assert v == pytest.approx(0.49 * gamma, abs=0.03)
    n35 = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, n_sigma=35, defect="no_window", **FAST))
    assert _at_opd(n35, scene, 83.3)[1] >= 0.9
    n35_window = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, n_sigma=35, **FAST))
    assert _at_opd(n35_window, scene, 83.3)[1] == 0.0
    bright = bs.s_t(2.0, 23.9)
    assert (
        _at_opd(run_scene(bright, JobConfig(field_n=128, det_n=512, levels=BRUTE, n_sigma=21, **FAST)), bright, 49.0)[0]
        >= 0.9
    )
    assert _at_opd(run_scene(bright, JobConfig(field_n=128, det_n=512, levels=BRUTE, **FAST)), bright, 49.0)[0] < 1e-3


def test_demodulated_v_gates_the_job_and_not_the_estimators_bias() -> None:
    """S-T at α = 2 mrad: V changes fast across the frame, and the low-pass alone misses the exact map by more than the
    limit. The gate is job against reference, both through the estimator, and it can fail: on a frame whose centre sits
    12 µm off, N = 14's alias at 31.8 µm reaches the lit pixels. At α = 2 with OPD 0 it would not reach them."""
    scene = bs.s_t(2.0, 6.0)
    reference = rf.UnfoldedScene(scene).pixel_maps(64)
    grid = {"field_n": 128, "det_n": 512, "levels": BRUTE, **FAST}
    good = e2.score(run_scene(scene, JobConfig(**grid)), scene, reference)
    assert good["v_demod_usage"] < 0.25
    assert good["v_demod_bias_usage"] > good["v_demod_usage"]
    planted = e2.score(run_scene(scene, JobConfig(n_sigma=14, **grid)), scene, reference)
    assert planted["v_demod_usage"] > 1.0


def test_the_wide_demodulated_gate_holds_the_job_to_the_exact_map_and_can_fail() -> None:
    """At 0.4f with the background removed the estimator alone stays inside the limit, so the job answers to the exact
    map and not only to itself through the same filter. N = 14's alias fails it, as the control of that name reads."""
    scene = bs.s_t(2.0, 6.0)
    reference = rf.UnfoldedScene(scene).pixel_maps(64)
    grid = {"field_n": 128, "det_n": 512, "levels": BRUTE, **FAST}
    good = e2.score(run_scene(scene, JobConfig(**grid)), scene, reference)
    assert good["v_demod_wide_usage"] < 1.0
    assert good["v_demod_wide_bias_usage"] < 1.0
    assert good["v_demod_wide_bias_usage"] < good["v_demod_bias_usage"]
    planted = e2.score(run_scene(scene, JobConfig(n_sigma=14, **grid)), scene, reference)
    assert planted["v_demod_wide_usage"] > 1.0
    control = {title: run for title, _, run in e2.negative_controls("S-T")}["고정 N = 14, 복조 V 폭 0.4f"]
    assert control()[0]


def _scored(**values: float) -> dict:
    """A case entry holding only what ``frame_not_applicable`` and ``criteria_of`` read."""
    score = {"i_rel_l2_ref": 1e-3, "v_pixel_usage": 1e-3, "v_pixel_lit_max": 0.5, **values}
    return {"label": "frame", "final_row": {"score": score}}


def _criteria(*entries: dict) -> dict:
    detail = {"cases": list(entries), "brute": [], "scans": [], "l5": {}}
    return {c.name: c.value for c in e2.criteria_of(detail)}


def test_identical_arms_pin_v_whatever_the_samples() -> None:
    """Balanced frames, by geometry: no OPD or shear at any pixel or emitter, and no glass between the arms."""
    for scene in (bs.s_t(0.0), bs.s_s(0.0), bs.s_ts(0.0), bs.s_w(), bs.s_w_lowtilt()):
        assert e2.arms_identical(scene), scene.name
    for scene in (bs.s_t(0.25), bs.s_t(2.0, 33.0), bs.s_s(132.5), bs.s_ts(133.0), bs.s_d(1.0), bs.s_ev_lowtilt()):
        assert not e2.arms_identical(scene), scene.name
    assert not e2.arms_identical(bs.s_li())  # no unfolded model: nothing to say


def test_v_rows_that_cannot_fail_leave_the_criteria_and_the_frames_intensity_stays() -> None:
    balanced = e2.frame_not_applicable(_scored(v_area_usage=1e-13), bs.s_s(0.0))
    assert set(balanced) == {"v_pixel_usage", "v_area_usage"}
    assert "V = 1" in balanced["v_pixel_usage"]
    windowed = e2.frame_not_applicable(_scored(v_pixel_lit_max=0.0), bs.s_t(2.0, 33.0))
    assert set(windowed) == {"v_pixel_usage"}
    assert "창" in windowed["v_pixel_usage"]
    assert e2.frame_not_applicable(_scored(), bs.s_t(2.0)) == {}
    # A job that lost the fringes the reference has is the row failing, not a row that cannot fail.
    assert e2.frame_not_applicable(_scored(v_pixel_lit_max=0.0, v_pixel_usage=25.0), bs.s_t(2.0)) == {}
    # Past the emitter cap the job drops the term by rule: its own statement, not the window's.
    capped = _scored(v_pixel_lit_max=0.0)
    capped["final_row"]["zero_mutual"] = True
    assert e2.frame_not_applicable(capped, bs.s_s(132.5)) == {}

    kept = _scored(v_pixel_usage=0.5, i_rel_l2_ref=2e-3)
    marked = {**_scored(v_pixel_usage=0.9, i_rel_l2_ref=3e-3), "not_applicable": windowed}
    values = _criteria(kept, marked)
    assert values["픽셀 V 허용치 사용률 (세기 ≥ 10 %)"] == 0.5
    assert values["세기 rel L2 (조밀 기준)"] == 3e-3
    assert "픽셀 V 허용치 사용률 (세기 ≥ 10 %)" not in _criteria(marked)


def test_a_final_that_differs_from_the_base_only_in_the_detector_is_not_a_row() -> None:
    """Far S-S: the rule's M is past 31, so the base is the final on a finer detector and ``change`` reads 0 exactly."""
    key = JobConfig(field_n=512, det_n=1024, m=(43, 15), surface_model="straight").key()
    entry = {
        "label": "far",
        "base": key,
        "base_row": {"m": [43, 15]},
        "final": {**key, "det_n": 256, "m": None},
        "final_row": {"m": [43, 15], "score": {}, "change": {"i_rel_l2": 0.0, "v_usage": 0.0}},
    }
    scene = bs.s_s(132.5, far=True)
    only_detector = e2.frame_not_applicable(entry, scene)
    assert "final_vs_base" in only_detector
    assert "최종 vs 기준점 |I| rel L2" not in _criteria({**entry, "not_applicable": only_detector})
    fewer = {**entry, "final_row": {**entry["final_row"], "m": [31, 15]}}
    coarser = {**entry, "final": {**entry["final"], "field_n": 256}}
    ruled = {**entry, "final": {**entry["final"], "l3_rule": True}}
    for other in (fewer, coarser, ruled):
        assert "final_vs_base" not in e2.frame_not_applicable(other, scene)
    assert _criteria({**fewer, "not_applicable": {}})["최종 vs 기준점 |I| rel L2"] == 0.0


def test_a_rung_equal_to_the_base_is_not_run_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """``m_scale = 1.0`` where the rule's M is past the base's floor: the base against itself, so no job. The rungs
    under it run as before, and the final combination does not move."""
    ran: list[str] = []
    passing = {"i_rel_l2": 1e-5, "v_usage": 1e-3, "v_max_err": 1e-5, "area_usage": 1e-3}

    def rung(ckpt, case, config, reference, base, tag: str = "") -> dict:
        ran.append(tag)
        return {"change": passing}

    monkeypatch.setattr(e2, "reference_maps", lambda scene: None)
    monkeypatch.setattr(e2, "rule_of", lambda scene: ((43, 15), {"m": [43, 15], "nyquist_px_per_fringe": None}))
    monkeypatch.setattr(e2, "_base_run", lambda *a: ({"m": [43, 15]}, e2.Maps(*[np.zeros((8, 8))] * 3, 1024)))
    monkeypatch.setattr(e2, "detector_row", lambda maps, n: {"det_n": n, "no_job": True, "change": passing})
    monkeypatch.setattr(e2, "det_controls", lambda maps, rule: [])
    monkeypatch.setattr(e2, "_run_ckpt", rung)
    case = e2.Case(0, "far", bs.s_s(bs.d_for_u_um(41.5, 1.0), far=True))
    entry = e2.protocol_case("S-S", case, None)
    assert "m_scale=1.0" not in ran
    assert {"m_scale=0.75", "m_scale=0.5"} <= set(ran)
    assert [row["row"] for row in entry["not_applicable_rows"]] == ["m_scale = 1"]
    assert all(row.get("value") != 1.0 for row in entry["table"] if row["factor"] == "m_scale")
    assert entry["chosen"]["m_scale"] == 0.5


class _FakeRecord:
    """``timed_section``'s record with every sample this long."""

    def __init__(self, ms: float) -> None:
        self.ms = ms
        self.samples_ms: list[float] = []

    @contextlib.contextmanager
    def sample(self):
        yield
        self.samples_ms.append(self.ms)

    def timing(self, **extra) -> dict:
        return {"official": True, **extra}


def _run_timed(
    monkeypatch: pytest.MonkeyPatch, ms: float, *, official: bool = True, name: str = "S-L", seen: list | None = None
) -> dict:
    """``run_timed`` of one case with the clock, the job and the files replaced: what it would have written."""
    entry = {
        "label": e2.scene_cases(name)[0].label,
        "final": JobConfig(field_n=128, det_n=128, surface_model="straight").key(),
        "final_row": {},
        "final_commit": "abc",
    }
    prior = {
        "criteria": [common.Criterion("세기 rel L2 (조밀 기준)", 1e-3, 5e-3, "<=").to_dict()],
        "negative_controls": [{"name": "control", "expected": "", "observed": "", "ok": True}],
        "notes_ko": ["kept", f"{e2.TIMED_TABLE} an earlier pass 99.0 s"],
    }
    written: dict = {}
    stub = SimpleNamespace(seconds={"total": 1.0}, m=(1, 1), n_sigma=1, n_nodes=1, n_replays=0)

    def write(exp, verdict, summary, criteria, **rest) -> None:
        written.update(verdict=verdict, summary=summary, criteria=criteria, **rest)

    monkeypatch.setattr(common, "official", lambda: official)
    monkeypatch.setattr(common, "timed_section", lambda: contextlib.nullcontext(_FakeRecord(ms)))
    monkeypatch.setattr(common, "cpu_slots", lambda n: contextlib.nullcontext())
    monkeypatch.setattr(common, "read_result", lambda exp: prior)
    monkeypatch.setattr(common, "write_result", write)
    monkeypatch.setattr(e2, "load_detail", lambda name: {"cases": [entry], "l5": {}})
    monkeypatch.setattr(e2, "job_changes_since", lambda commit: [])
    monkeypatch.setattr(
        e2, "run_scene", lambda scene, config: (seen.append(config) if seen is not None else None, stub)[1]
    )
    e2.run_timed(name, None)
    return written


def test_s_l_b_is_timed_on_one_worker_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every wavelength is a build, which holds the GIL: 4 workers read 70.6 s, 1 reads 28 s, the same bits."""
    seen: list = []
    written = _run_timed(monkeypatch, 30e3, name="S-L-B", seen=seen)
    assert [config.workers for config in seen] == [1] * e2.TIMED_RUNS
    assert any("작업자 1개" in note for note in written["notes_ko"])
    seen.clear()
    written = _run_timed(monkeypatch, 30e3, seen=seen)
    assert [config.workers for config in seen] == [None] * e2.TIMED_RUNS  # everywhere else the job's own default
    assert not any("작업자 1개" in note for note in written["notes_ko"])


def test_an_official_run_past_60_s_goes_to_the_user_with_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan row E2 and RK2. 미완료 would say that the measurement has yet to happen."""
    written = _run_timed(monkeypatch, 61e3)
    assert written["verdict"] == "사용자 보고"
    assert "60 s 불가" in written["summary"]
    assert written["timing"]["per_case"][0]["max_ms"] == 61e3
    assert written["timing"]["per_case"][0]["final_commit"] == "abc"
    assert "kept" in written["notes_ko"]
    assert any("61.0 s" in note for note in written["notes_ko"])
    assert not any("99.0 s" in note for note in written["notes_ko"])


def test_an_official_run_inside_60_s_passes_and_an_unofficial_one_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    good = _run_timed(monkeypatch, 59e3)
    assert good["verdict"] == "합격"
    assert "60 s 불가" not in good["summary"]
    assert good["notes_ko"] == ["kept"]
    assert _run_timed(monkeypatch, 61e3, official=False)["verdict"] == "미완료"


def _timed_entries(name: str) -> list[dict]:
    return [{"label": c.label, "final": {"field_n": 128}, "final_commit": "abc"} for c in e2.scene_cases(name)]


def test_an_official_run_refuses_a_missing_case_before_any_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """A case missing from ``detail`` would go untimed and the scene could still pass."""
    monkeypatch.setattr(e2, "job_changes_since", lambda commit: [])
    entries = _timed_entries("S-T")
    assert e2.timed_refusals("S-T", {"cases": entries}) == []
    gone = entries[0]["label"]
    assert gone in " ".join(e2.timed_refusals("S-T", {"cases": entries[1:]}))
    no_final = [{k: v for k, v in entries[0].items() if k != "final"}, *entries[1:]]
    assert gone in " ".join(e2.timed_refusals("S-T", {"cases": no_final}))
    unknown = {**entries[0], "label": "old frame"}
    assert "old frame" in " ".join(e2.timed_refusals("S-T", {"cases": [*entries, unknown]}))

    def no_job(scene, config):
        raise AssertionError("an official run started on a refused result")

    monkeypatch.setattr(e2, "run_scene", no_job)
    monkeypatch.setattr(e2, "load_detail", lambda name: {"cases": entries[1:], "l5": {}})
    monkeypatch.setattr(common, "official", lambda: True)
    with pytest.raises(SystemExit, match="official"):
        e2.run_timed("S-T", None)


def test_an_official_run_refuses_a_final_older_than_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = _timed_entries("S-T")
    monkeypatch.setattr(e2, "job_changes_since", lambda commit: ["f00d"])
    refusals = e2.timed_refusals("S-T", {"cases": entries})
    assert len(refusals) == len(entries)
    assert "f00d" in refusals[0]
    monkeypatch.setattr(e2, "job_changes_since", lambda commit: [])
    unstamped = [{k: v for k, v in entries[0].items() if k != "final_commit"}, *entries[1:]]
    assert "--stamp" in " ".join(e2.timed_refusals("S-T", {"cases": unstamped}))


def test_job_changes_read_the_three_job_files_and_not_the_listed_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A change only to the driver's scoring does not count: the log is limited to these paths."""
    listed = next(iter(e2.NO_NUMBER_CHANGE))
    calls: list[tuple[str, ...]] = []
    answers = {"log": "new1\n" + listed, "status": ""}

    def git(*args: str) -> str | None:
        calls.append(args)
        return answers[args[0]]

    monkeypatch.setattr(common, "_git", git)
    assert e2.job_changes_since("abc") == ["new1"]
    log = next(c for c in calls if c[0] == "log")
    assert "abc..HEAD" in log
    assert log[-3:] == e2.JOB_SOURCES
    assert all(name.rsplit("/", 1)[1] in ("fringe_job.py", "accel.py", "references.py") for name in e2.JOB_SOURCES)
    answers.update(log="", status=" M scripts/bench_p0/proto/accel.py")
    assert e2.job_changes_since("abc") == ["uncommitted edit"]
    answers.update(log=None, status="")
    assert e2.job_changes_since("gone") == ["git cannot compare gone"]


def test_final_commit_is_the_row_s_and_not_head(tmp_path) -> None:
    """``env`` stamps HEAD over rows older than that, so the commit comes from the checkpoint entry. An adopted L5's
    final row is its measurement's ``l5_row`` with ``change`` added."""
    ckpt = common.Checkpoint("E2.x", tmp_path / "x.jsonl")
    row = ckpt.put({"a": 1}, {"seconds": {"total": 1.5}})
    measured = ckpt.put({"a": 2}, {"l5_row": {"seconds": {"total": 2.5}}, "i_rel_l2": 1e-5})
    ckpt._entries[common.param_hash({"a": 1})]["commit"] = "older"
    ckpt._entries[common.param_hash({"a": 2})]["commit"] = "measured"
    assert e2._commit_of_row(ckpt, row) == "older"
    assert e2._commit_of_row(ckpt, {**measured["l5_row"], "change": {}}) == "measured"
    assert e2._commit_of_row(ckpt, {"seconds": {"total": 9.0}}) is None
    assert e2._commit_of_row(ckpt, None) is None


def test_stamping_runs_no_job_and_writes_only_the_detail(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    ckpt = common.Checkpoint("E2.x", tmp_path / "x.jsonl")
    row = ckpt.put({"a": 1}, {"seconds": {"total": 1.5}})
    ckpt._entries[common.param_hash({"a": 1})]["commit"] = "older"
    detail = {
        "cases": [
            {"label": "found", "final_row": row},
            {"label": "kept", "final_row": {"seconds": {"total": 9.0}}, "final_commit": "stored"},
            {"label": "none", "final_row": {"seconds": {"total": 8.0}}},
        ]
    }
    details: list[dict] = []
    monkeypatch.setattr(e2, "load_detail", lambda name: detail)
    monkeypatch.setattr(common, "checkpoint", lambda exp: ckpt)
    monkeypatch.setattr(common, "write_detail", lambda exp, d: details.append(d))
    monkeypatch.setattr(common, "write_result", lambda *a, **k: pytest.fail("the result must not be rewritten"))
    e2.stamp_final("S-L")
    commits = {c["label"]: c.get("final_commit") for c in details[0]["cases"]}
    assert commits == {"found": "older", "kept": "stored", "none": None}


def test_d_max_from_the_frame_centre_is_caught_by_the_pixels() -> None:
    """F33: the centre pixel alone gives too few σ. The alias keeps 3Δ_FWHM from the centre, so the pixels at 10 % of
    the peak (±8.6 µm) do not see it; the pixels at 1e-3 of the peak (±14.9 µm) do. The threshold matters here."""
    scene = bs.s_t(2.0, 6.0)
    reference = rf.UnfoldedScene(scene).pixel_maps(REF_N)
    good = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, **FAST))
    planted = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=BRUTE, defect="d_max_center", **FAST))
    assert planted.n_sigma < good.n_sigma
    assert _usage(good, reference, frac=1e-3) < 0.5
    assert _usage(planted, reference) < 1.0
    assert _usage(planted, reference, frac=1e-3) > 1.0


def test_shear_frame_brute_force_against_the_dense_integral() -> None:
    """S-TS with M and N from the rules, through L0 and through L1′ + L3 with one envelope node."""
    scene = bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0))
    reference = rf.UnfoldedScene(scene).pixel_maps(REF_N)
    brute = run_scene(scene, JobConfig(field_n=128, det_n=128, levels=BRUTE, m=(15, 3), n_sigma=13, **FAST))
    fast = run_scene(scene, JobConfig(field_n=128, det_n=128, levels=L1_PRIME, m=(15, 3), n_env=1, **FAST))
    assert brute.n_replays > fast.n_replays
    assert _usage(brute, reference) < 0.25
    assert _usage(fast, reference) < 0.25
    assert mt.rel_l2(fast.intensity, brute.intensity) < 5e-3


def test_raw_l1_breaks_at_large_shear_and_l1_prime_repairs_it() -> None:
    """Plan line 281, on the pair: τ_ab over the band, here 1.39 µm at the emitter's edge. The planted raw L1 misses by
    more than the tolerance; L1′ on the same one node does not."""
    scene = bs.s_ts(3000.0, bs.delta_t_for_opd_mm(0.0, 3000.0))
    reference = rf.UnfoldedScene(scene).pixel_maps(REF_N)
    grid = {"field_n": 128, "det_n": 128, "m": (61, 3), "n_env": 1, **FAST}
    raw = run_scene(scene, JobConfig(levels=L1_RAW, **grid))
    prime = run_scene(scene, JobConfig(levels=L1_PRIME, **grid))
    assert _usage(raw, reference) > 1.0
    assert _usage(prime, reference) < 0.5


def test_lut_equals_the_direct_sum_within_its_interpolation_error() -> None:
    """F27: a linear LUT against the same σ sum done pixel by pixel. Its error falls with the step squared, which is
    what a planted plan-sized step of Δ_FWHM/16 shows beside the job's default."""
    scene = bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0))
    kwargs = {"field_n": 128, "det_n": 128, "m": (9, 3), "n_env": 3, **FAST}
    lut = run_scene(scene, JobConfig(levels=L1_PRIME, **kwargs))
    coarse = run_scene(scene, JobConfig(levels=L1_PRIME, lut_per_fwhm=16, **kwargs))
    direct = run_scene(scene, JobConfig(levels=frozenset({"L1", "L1p", "L2", "L4"}), **kwargs))
    fine_err = mt.rel_l2(lut.mutual[(0, 1)], direct.mutual[(0, 1)])
    coarse_err = mt.rel_l2(coarse.mutual[(0, 1)], direct.mutual[(0, 1)])
    assert fine_err < 1e-4
    assert coarse_err > 8.0 * fine_err
    assert np.array_equal(lut.arm_intensity[0], direct.arm_intensity[0])


def test_l3_rule_on_a_lens_arm_turns_the_lut_off() -> None:
    """Plan line 284, F26: LA1131's colour moves Δ_ab by more than 0.05 rad at one node, and the nodes the test asks for
    pass N_σ/2. Direct then, every σ built; with the rule off the job takes the single node it was given."""
    scene = bs.s_l_b()
    kwargs = {"field_n": 128, "det_n": 128, "levels": L1_RAW, "n_env": 1, **FAST}
    ruled = plan_job(scene, JobConfig(l3_rule=True, **kwargs))
    assert ruled.lut_rule["excursion_given_rad"] > 0.05
    assert ruled.l3_off
    assert ruled.node_sigma.size == ruled.spectrum.n
    free = plan_job(scene, JobConfig(**kwargs))
    assert free.lut_rule is None
    assert not free.l3_off
    assert free.node_sigma.size == 1


def test_l3_rule_leaves_a_mirror_scene_alone() -> None:
    plan = plan_job(bs.s_ts(133.0), JobConfig(field_n=128, det_n=128, levels=L1_PRIME, n_env=1, l3_rule=True, **FAST))
    assert plan.lut_rule is None
    assert plan.uses_lut


@pytest.mark.parametrize(("d_um", "centred_max"), [(133.0, 0.6), (400.0, 0.6)])
def test_four_step_frames_must_straddle_the_opd(d_um: float, centred_max: float) -> None:
    """Dense integrals alone, so no job in it: four frames up one side of the coherence envelope bias V past the limit
    of §6.2; centred on the frame's OPD they do not."""
    delta_um = 4.0
    value = rf.v_shear(d_um, delta_um, 0.2, 100.0, 0.53, 0.03)
    tolerance = 0.02 * max(value, 0.2)

    def usage(offset: float) -> float:
        frames = e2.four_step_frames(d_um, delta_um, offset)
        dense = e2._four_step_v([e2._dense_area(f) for f in frames])
        model = rf.UnfoldedScene(frames[0])
        return abs(dense - value * math.exp(-((d_um * 1e-3) ** 2) / (2.0 * model.w_mm**2))) / tolerance

    assert usage(-1.5) < centred_max
    assert usage(0.0) > 1.0


@pytest.mark.parametrize("d_um", [133.0, 400.0])
def test_four_step_row_through_the_job(d_um: float) -> None:
    """The scan's own row: the job's frames, centred under the limit and off centre over it, and beside each the dense
    integrals' answer, so a change in either shows which one moved."""
    row = e2.four_step_row(d_um, 4.0, JobConfig(field_n=128, det_n=128, levels=L1_PRIME, n_env=1, **FAST))
    assert row["v_dev"] < 1.0
    assert row["v_dev_off_centre"] > 1.0
    assert row["v_four_step"] == pytest.approx(row["v_four_step_dense"], abs=2e-3)
    assert row["v_four_step_off_centre"] == pytest.approx(row["v_four_step_dense_off_centre"], abs=2e-3)


def _synthetic_maps(n: int, half_mm: float, w_mm: float, period_mm: float | None) -> e2.Maps:
    """Two Gaussian arms, equal, with fringes along x when ``period_mm`` is given."""
    pitch = 2.0 * half_mm / n
    axis = (np.arange(n) - n // 2) * pitch
    x, y = np.meshgrid(axis, axis)
    arm = np.exp(-2.0 * (x * x + y * y) / (w_mm * w_mm))
    phase = np.zeros_like(x) if period_mm is None else 2.0 * np.pi * x / period_mm
    return e2.Maps(arm, arm, arm * np.exp(1j * phase), n)


def test_a_detector_row_judges_the_image_and_can_fail() -> None:
    """A fringe-free beam on ±8 mm passes 256² and fails 16². Fringes of 150 µm, as S-T at α = 2 mrad, pass at 8 px per
    fringe and fail below, at 4 px and under 2 px: the same samples, read through the row's cubic spline."""
    smooth = _synthetic_maps(1024, 8.0, 2.0, None)
    assert e2.passes_quarter(e2.detector_row(smooth, 256)["change"])
    low = e2.detector_row(smooth, 16)
    assert not e2.passes_quarter(low["change"])
    assert low["no_job"]
    assert low["kernel"] == e2.DET_KERNEL
    assert low["other_kernels"]["i_rel_l2_fourier"] < low["change"]["i_rel_l2"]  # why Fourier cannot be the kernel

    fringes = _synthetic_maps(1024, 6.0, 2.0, 0.15)
    pitch_ok = e2.detector_row(fringes, 512)  # 6.4 px per fringe
    coarse = e2.detector_row(fringes, 256)  # 3.2 px
    aliased = e2.detector_row(fringes, 64)  # 0.8 px
    assert pitch_ok["change"]["i_rel_l2"] < coarse["change"]["i_rel_l2"] < aliased["change"]["i_rel_l2"]
    assert not e2.passes_quarter(coarse["change"])
    assert not e2.passes_quarter(aliased["change"])


def test_detector_controls_include_the_fringes_nyquist() -> None:
    """On a frame with fringes a second control sits below 2 px per fringe; a frame without has only 16²."""
    fringes = _synthetic_maps(1024, 6.0, 2.0, 0.15)
    rows = e2.det_controls(fringes, {"nyquist_px_per_fringe": 6.4, "det_n": 512})
    assert [r["det_n"] for r in rows] == [16, 128]
    assert all(r["failed"] for r in rows)
    smooth = _synthetic_maps(1024, 8.0, 2.0, None)
    only = e2.det_controls(smooth, {"nyquist_px_per_fringe": 1e9, "det_n": 256})
    assert [r["det_n"] for r in only] == [16]
    assert only[0]["failed"]


def test_a_windowed_frame_records_the_nyquist_control_as_not_applicable() -> None:
    """S-T's 66 ± 24: a carrier in the geometry, no fringe on the detector, so a sub-Nyquist grid has nothing to lose
    and that control could not fail. It says so, with the reason; the 16² control still runs and fails."""
    scene = bs.s_t(2.0, 33.0)
    maps = e2.Maps.of(run_scene(scene, JobConfig(field_n=128, det_n=1024, levels=BRUTE, n_env=None, **FAST)))
    assert not e2.fringes_survive(maps)[0]
    rows = e2.det_controls(maps, {"nyquist_px_per_fringe": 5.09, "det_n": 512})
    assert [("not_applicable" in r) for r in rows] == [True, False]
    assert "V 최대" in rows[0]["not_applicable"]
    assert rows[1]["det_n"] == 16
    assert rows[1]["failed"]
    detail = {"cases": [{"label": "66±24", "det_controls": rows}]}
    assert [n["ok"] for n in e2._det_negatives(detail)] == [True]
    assert "해당 없음" in e2._det_not_applicable(detail)[0]


def test_half_integer_u_against_the_sinc() -> None:
    """§6.4: S-S at u = 1.5 with the rule's M, against the area integral, with the shear overlap removed."""
    d_um = bs.d_for_u_um(1.5, 0.2)
    scene = bs.s_s(d_um)
    result = run_scene(scene, JobConfig(field_n=128, det_n=128, m=(23, 3), **FAST))
    v = mt.v_area(result.mutual[(0, 1)], *result.arm_intensity, shear_mm=d_um * 1e-3, w_mm=2.0)
    assert v == pytest.approx(rf.v_shear(d_um, d_um, 0.2, 100.0, 0.53), abs=0.02 * 0.2122)


def test_fixed_m_at_u_equal_m_returns_a_false_v_of_one() -> None:
    """Plan line 666: the regression control. M = 5 at u = 5 reads V near 1 where the truth is 0; the rule's M does
    not."""
    d_um = bs.d_for_u_um(5.0, 0.2)
    scene = bs.s_s(d_um)
    planted = run_scene(scene, JobConfig(field_n=128, det_n=128, m=(5, 3), **FAST))
    assert mt.v_mutual(planted.mutual[(0, 1)], *planted.arm_intensity) > 0.8
    ruled = run_scene(scene, JobConfig(field_n=128, det_n=128, m=(41, 3), **FAST))
    assert mt.v_mutual(ruled.mutual[(0, 1)], *ruled.arm_intensity) < 0.01


def test_beam_shift_and_m3_are_caught_on_the_balanced_scene() -> None:
    """S-W′, u = 0, S/w = 5: area V says 1 for every one of them. Intensity sees M = 3 and the beams that do not
    walk."""
    scene = bs.s_w_lowtilt()
    reference = rf.UnfoldedScene(scene).pixel_maps(REF_N)
    good = run_scene(scene, JobConfig(field_n=256, det_n=256, **FAST))
    assert good.m[0] >= 15
    assert _i_rel(good, reference) < 5e-3
    m3 = run_scene(scene, JobConfig(field_n=256, det_n=256, m=(3, 3), **FAST))
    assert _i_rel(m3, reference) > 0.1
    still = run_scene(scene, JobConfig(field_n=256, det_n=256, m=good.m, defect="no_beam_shift", **FAST))
    assert _i_rel(still, reference) > 0.5


# --- rules of the job -----------------------------------------------------------------------------------------------


def test_field_grid_rule_is_computed_and_enforced() -> None:
    """Lane sheet T3: a violation is a defect in the run, not a result."""
    far = bs.s_s(bs.d_for_u_um(5.5, 1.0), far=True)
    with pytest.raises(GridRuleViolation):
        plan_job(far, JobConfig(field_n=256, surface_model="straight"))
    plan = plan_job(far, JobConfig(field_n=512, surface_model="straight"))
    assert plan.field_tilt_rad <= bs.INPUT_TILT_LIMIT
    assert plan.field_tilt_rad == pytest.approx(bs.input_tilt_phase(far), rel=1e-9)  # the plan's ±6 mm window
    assert plan.arms[0].plane.dx_mm == pytest.approx(2.0 * bs.field_half_window_mm(far) / 512)
    allowed = plan_job(far, JobConfig(field_n=256, surface_model="straight", allow_tilt_violation=True))
    assert allowed.field_tilt_rad > bs.INPUT_TILT_LIMIT


def test_the_rules_choose_what_the_plan_says() -> None:
    """Spectrum and emitter counts of plan lines 241, 250-259 on real frames, small to large shear."""
    points = {0.0: 5, 133.0: 15, 400.0: 24, 1391.0: 44}
    for d_um, m_x in points.items():
        plan = plan_job(bs.s_ts(d_um, bs.delta_t_for_opd_mm(0.0, d_um)), JobConfig(field_n=128, det_n=128, **FAST))
        assert plan.m[0] == m_x
        assert plan.n_sigma_rule == 12
    assert plan_job(bs.s_t(2.0), JobConfig(field_n=128, det_n=512, **FAST)).n_sigma_rule == 22
    assert plan_job(bs.s_t(2.0, 33.0), JobConfig(field_n=128, det_n=512, **FAST)).n_sigma_rule == 32
    no_l4 = plan_job(bs.s_ts(0.0), JobConfig(field_n=128, det_n=128, levels=frozenset({"L2"}), **FAST))
    assert no_l4.m == (15, 15)


def test_the_rule_on_an_image_plane_sees_the_shift_and_no_slope() -> None:
    """S-LI: every ray of an emitter lands on one point. The balanced arms have u = 0 and S/w sets M = 18 (plan 764); a
    fit of τ on that point would otherwise invent a slope of 1e10."""
    plan = plan_job(bs.s_li(), JobConfig(surface_model="straight"))
    assert plan.m == (18, 18)
    assert plan.rule.rule_x.u < 1e-3
    assert not plan.zero_mutual


def test_past_the_cap_the_interference_term_goes_and_says_so() -> None:
    """Plan line 262, AC-34: u > 80 needs more than m_cap = 161. The axis keeps the points intensity needs, the mutual
    term is 0, and the warning records it; a job that summed it would bring back a false contrast."""
    scene = bs.s_s(bs.d_for_u_um(90.0, 1.0), far=True)
    plan = plan_job(scene, JobConfig(surface_model="straight"))
    assert plan.zero_mutual
    assert plan.warnings["coherence_undersampled"] == 1
    assert plan.rule.rule_x.u > 80.0
    assert plan.m == (15, 15)


def test_nyquist_promotes_the_detector_and_records_it() -> None:
    """Plan lines 268-272: α = 2 mrad needs 512² at 530/30 nm; 256² asks for it, and without promotion it says so."""
    scene = bs.s_t(2.0)
    promoted = plan_job(scene, JobConfig(field_n=128, det_n=256, **FAST))
    assert promoted.det.nx == 512
    kept = run_scene(scene, JobConfig(field_n=128, det_n=256, promote=False, n_env=1, levels=L1_RAW, **FAST))
    assert kept.det.nx == 256
    assert any("fringe sampling" in d for d in kept.defects)


def test_a_rejected_arm_leaves_the_job_running() -> None:
    """Bridge rule 8: a path that fails is recorded; the other arm's intensity comes out."""
    scene = bs.s_t(0.0)
    tiny = tuple(replace(p, position=(50.0, p.position[1], p.position[2])) if p.id == "M1" else p for p in scene.parts)
    result = run_scene(replace(scene, parts=tiny), JobConfig(field_n=128, det_n=128, levels=BRUTE, **FAST))
    assert len(result.rejected) == 1
    assert result.rejected[0][1] == "path_no_chief"
    assert len(result.arm_intensity) == 1
    assert not result.mutual


def test_worker_count_changes_no_bit() -> None:
    """The sum is added in a fixed order, each task on a budget of 1."""
    scene = bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0))
    kwargs = {"field_n": 128, "det_n": 128, "m": (5, 3), "n_env": 2, "levels": L1_PRIME, **FAST}
    one = run_scene(scene, JobConfig(workers=1, **kwargs))
    two = run_scene(scene, JobConfig(workers=2, **kwargs))
    assert np.array_equal(one.intensity, two.intensity)


def test_counts_of_a_job_add_up() -> None:
    """Replays are what the budget table prices: arms × emitters × nodes, the on-axis emitter being its own build."""
    scene = bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0))
    result = run_scene(scene, JobConfig(field_n=128, det_n=128, m=(5, 3), n_env=2, levels=L1_PRIME, **FAST))
    assert result.n_nodes == 2
    assert result.n_replays == 2 * 2 * (5 * 3 - 1)
    assert result.n_builds == 2 * (1 + 2)  # the centre node of the plan, and the two nodes
    assert result.interp_misses == 2
    for name in ("build", "input", "replay", "compose", "lut", "trace", "total"):
        assert result.seconds[name] > 0.0


# --- the fast paths -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scene",
    [bs.s_ts(133.0), bs.s_t(2.0), bs.s_s(132.5)],
    ids=["six mirrors", "tilted mirror", "two mirrors"],
)
def test_straight_path_is_the_folded_path(scene) -> None:
    """Field, frame and OPL against ``surface_op.ray`` on the folded path, on axis and for an off-axis emitter."""
    grid = GridSpec(n=128, preview_n=128, n_max=128)
    wl = scene.source.wl_um
    for arm in scene.arms_at(scene.detector.id):
        path = arm_path(scene, arm)
        led = scene_led(scene, path)
        twin = accel.straight_path(path)
        assert twin is not None
        plane = pipeline(path, grid, "ray").input_plane()
        folded = run_arm(path, grid, "ray", input_field=emitter_input(path, plane, led, wl, (0.0, 0.0), path.source.na))
        straight = twin.straight
        plane_s = pipeline(straight, grid, "thin").input_plane()
        given = emitter_input(straight, plane_s, led, wl, (0.0, 0.0), path.source.na)
        built = run_arm(straight, grid, "thin", input_field=given)
        arm_s = accel.straight_arm(twin, straight, built.cache, built.input, built.warnings)
        assert np.max(np.abs(np.asarray(folded.field.frame.matrix) - np.asarray(arm_s.field.frame.matrix))) < 1e-11
        assert arm_s.opl_mm == pytest.approx(folded.opl_mm, abs=1e-10)
        assert mt.rel_l2(np.asarray(arm_s.field.u), np.asarray(folded.field.u)) < 3e-6
        xy = (0.08, -0.05)
        a = folded.replay(emitter_input(path, plane, led, wl, xy, path.source.na)[0])
        b = arm_s.replay(emitter_input(straight, plane_s, led, wl, xy, path.source.na)[0])
        assert mt.rel_l2(np.asarray(b.u), np.asarray(a.u)) < 3e-6


def test_straight_path_flips_on_an_odd_count_of_mirrors() -> None:
    """One mirror, an off-axis emitter: the folded replay against the straight one. A planted missing flip misses."""
    scene = bs.Scene(
        "odd",
        {},
        (
            bs.Part("COL", "lens_ideal", (0.0, 0.0, -50.0), bs.Z, 20.0, {"f_mm": 100.0}),
            bs.Part("M", "mirror", (0.0, 0.0, 0.0), bs._unit(0.0, 1.0, -1.0), 20.0),
        ),
        bs.Source("led", (0.0, 0.0, -150.0), bs.Z, bs.X, bs.LED_UM, 2.0, emitter_mm=(0.2, 0.2), theta_rad=0.02),
        (bs.Detector("D", (0.0, 150.0, 0.0), (0.0, -1.0, 0.0), bs.X, 8.0, 128),),
        128,
        (bs.Arm("D", ("M:R", "D"), ("COL:P", "M:R", "D")),),
        ("intensity",),
    )
    path = arm_path(scene, scene.arms[0])
    led = scene_led(scene, path)
    twin = accel.straight_path(path)
    assert twin.flips == 1
    grid = GridSpec(n=128, preview_n=128, n_max=128)
    wl = scene.source.wl_um
    plane = pipeline(path, grid, "ray").input_plane()
    folded = run_arm(path, grid, "ray", input_field=emitter_input(path, plane, led, wl, (0.0, 0.0), path.source.na))
    straight = twin.straight
    plane_s = pipeline(straight, grid, "thin").input_plane()
    built = run_arm(
        straight, grid, "thin", input_field=emitter_input(straight, plane_s, led, wl, (0.0, 0.0), path.source.na)
    )
    arm_s = accel.straight_arm(twin, straight, built.cache, built.input, built.warnings)
    assert np.max(np.abs(np.asarray(folded.field.frame.matrix) - np.asarray(arm_s.field.frame.matrix))) < 1e-11
    xy = (0.08, -0.05)
    a = np.asarray(folded.replay(emitter_input(path, plane, led, wl, xy, path.source.na)[0]).u)
    b = np.asarray(arm_s.replay(emitter_input(straight, plane_s, led, wl, xy, path.source.na)[0]).u)
    assert mt.rel_l2(b, a) < 3e-6
    assert mt.rel_l2(accel._flip_y(b), a) > 0.5


def test_a_reachable_iris_or_glass_keeps_the_path_folded() -> None:
    assert accel.straight_path(arm_path(bs.s_d(2.0), bs.s_d(2.0).arms[1])) is None  # the plate
    scene = bs.s_ts(133.0)
    tight = tuple(replace(p, radius_mm=6.0) if p.id == "Ta2" else p for p in scene.parts)
    narrowed = replace(scene, parts=tight)
    assert accel.straight_path(arm_path(narrowed, narrowed.arms[0])) is None


def test_thin_on_a_flat_mirror_is_the_ray_operator() -> None:
    """The surface model of mirror paths, at 45° and with a tilted mirror."""
    scene = bs.s_t(2.0)
    grid = GridSpec(n=128, preview_n=128, n_max=128)
    wl = scene.source.wl_um
    for arm in scene.arms_at(scene.detector.id):
        path = arm_path(scene, arm)
        led = scene_led(scene, path)
        assert accel.surface_model_for(path) == "thin"
        plane = pipeline(path, grid, "ray").input_plane()
        given = emitter_input(path, plane, led, wl, (0.0, 0.0), path.source.na)
        a = run_arm(path, grid, "ray", input_field=given)
        b = run_arm(path, grid, "thin", input_field=given)
        assert mt.rel_l2(np.asarray(b.field.u), np.asarray(a.field.u)) < 3e-6
    plate = bs.s_d(2.0)
    assert accel.surface_model_for(arm_path(plate, plate.arms[1])) == "ray"


@pytest.mark.parametrize("n", [128, 512])
def test_emitter_fields_equal_point_field(n: int) -> None:
    """To float32 rounding, across wavelengths, small and large emitters, inside and outside the cone mask."""
    for scene in (bs.s_ts(133.0), bs.s_s(291.5, far=True)):
        path = arm_path(scene, 0)
        led = scene_led(scene, path)
        plane = pipeline(path, GridSpec(n=n, preview_n=n, n_max=n), "thin").input_plane()
        assert accel.EmitterFields.supported(plane, led)
        fast = accel.EmitterFields(plane, led, path.source.na)
        half = max(scene.source.emitter_mm) / 2.0
        for wl in (0.515, 0.53, 0.545):
            for xy in ((0.0, 0.0), (half, half), (-half, 0.3 * half)):
                exact = emitter_input(path, plane, led, wl, xy, path.source.na)[0]
                mine = fast.field(wl, xy)
                assert mt.rel_l2(np.asarray(mine.u), np.asarray(exact.u)) < 1.5e-6
                assert (mine.dx, mine.n, mine.s_mm, mine.ref_R) == (exact.dx, exact.n, exact.s_mm, exact.ref_R)
                assert mine.frame == exact.frame


def test_emitter_fields_on_a_straight_twin_use_the_twin_distance() -> None:
    """S-LI has no collimator first: the folded path enters at the splitter, 150 mm from the emitter, its straight twin
    at the lens, 400 mm. The fast field is the sphere about the emitter from the plane it lies on, or the replay is
    wrong."""
    scene = bs.s_li()
    plan = plan_job(scene, JobConfig(field_n=128, det_n=128, m=(3, 3), surface_model="straight"))
    for arm, built in zip(plan.arms, plan.centre_arms, strict=True):
        assert arm.twin is not None
        straight = arm.twin.straight
        assert straight.source.distance_mm == pytest.approx(400.0)
        assert arm.fields.r0 == pytest.approx(400.0)
        xy = (0.05, -0.03)
        exact = emitter_input(straight, arm.plane, plan.led, scene.source.wl_um, xy, plan.na)[0]
        assert mt.rel_l2(np.asarray(arm.fields.field(scene.source.wl_um, xy).u), np.asarray(exact.u)) < 1.5e-6
        out = built.replay(exact)
        assert not any(code == "energy_loss" for code, _ in built.cache.replay_warnings())
        assert float(np.sum(np.abs(np.asarray(out.u)) ** 2)) > 0.0


def test_arms_entering_on_different_planes_keep_the_source_between_them() -> None:
    """A point source lights each arm's first operator at its own distance, 150 and 250 mm on S-LI's folded path. Each
    field has peak 1 on its plane, so the job scales it by 1/r0: a balanced interferometer has equal arms and V = 1, the
    folded and the straight paths the same intensity. Before: power ratio 2.78, V 0.882, folded vs straight 0.999."""
    scene = bs.s_li()
    grid = {"field_n": 128, "det_n": 128, "m": (3, 3)}
    folded = run_scene(scene, JobConfig(surface_model="ray", **grid))
    straight = run_scene(scene, JobConfig(surface_model="straight", **grid))
    assert float(folded.arm_intensity[0].sum() / folded.arm_intensity[1].sum()) == pytest.approx(1.0, rel=2e-3)
    assert mt.v_mutual(folded.mutual[(0, 1)], *folded.arm_intensity) == pytest.approx(1.0, abs=2e-3)
    assert mt.v_mutual(straight.mutual[(0, 1)], *straight.arm_intensity) == pytest.approx(1.0, abs=2e-3)
    assert mt.rel_l2(straight.intensity, folded.intensity) < 5e-3


def test_arms_on_one_plane_keep_their_coefficients_exactly() -> None:
    """With a collimator first both arms enter on its plane and nothing is scaled, down to the last bit."""
    for scene in (bs.s_t(), bs.s_s(132.5), bs.s_ts(133.0), bs.s_d(2.0), bs.s_l_b()):
        plan = plan_job(scene, JobConfig(field_n=128, det_n=128, surface_model="straight"))
        for arm, tokens in zip(plan.arms, scene.arms_at(scene.detector.id), strict=True):
            assert arm.coeff == arm_coefficient(scene, tokens.path)


def test_emitter_fields_refuse_what_they_do_not_model() -> None:
    scene = bs.s_ts(133.0)
    path = arm_path(scene, 0)
    led = scene_led(scene, path)
    plane = pipeline(path, GridSpec(n=128, preview_n=128, n_max=128), "thin").input_plane()
    assert not accel.EmitterFields.supported(plane, replace(led, pattern="lambertian", pattern_param=1.0))
    frame = cmp.Frame(((0.0, 1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
    assert not accel.EmitterFields.supported(replace(plane, frame=frame), led)


@pytest.mark.parametrize("order", [1, 3])
def test_separable_map_equals_the_full_map(order: int) -> None:
    """Coarser and finer detector, a window larger than the field, on a tilted arm's real geometry."""
    scene = bs.s_t(2.0)
    rng = np.random.default_rng(5)
    for n_det, half in ((64, 6.0), (256, 6.0), (256, 11.0)):
        det = detector_of(replace(scene, detectors=(replace(scene.detector, half_width_mm=half),)), n_det)
        path = arm_path(scene, 0)
        plane = pipeline(path, GridSpec(n=128, preview_n=128, n_max=128), "thin").input_plane()
        led = scene_led(scene, path)
        arm = run_arm(
            path,
            GridSpec(n=128, preview_n=128, n_max=128),
            "thin",
            input_field=emitter_input(path, plane, led, 0.53, (0.0, 0.0), path.source.na),
        )
        xi, eta, zeta, _ = cmp.frame_coordinates(arm.field.frame, det)
        ref = cmp.reference_path(arm.field, xi, eta, zeta)
        full = cmp.InterpMap(arm.field.u.shape, arm.field.dx, arm.field.dy, ref.xi, ref.eta, order)
        product = accel.SeparableMap.of(full)
        assert product is not None
        u = (rng.normal(size=arm.field.u.shape) + 1j * rng.normal(size=arm.field.u.shape)).astype(np.complex64)
        assert mt.rel_l2(product.apply(u), full.apply(u)) < 2e-6
    twisted = cmp.InterpMap(u.shape, 0.1, 0.1, *np.meshgrid(np.linspace(-5, 5, 32), np.linspace(-5, 5, 32)), order)
    assert accel.SeparableMap.of(twisted) is not None
    grid = np.linspace(-5, 5, 32)
    x, y = np.meshgrid(grid, grid)
    assert accel.SeparableMap.of(cmp.InterpMap(u.shape, 0.1, 0.1, x + 0.2 * y, y, order)) is None


def test_envelope_nodes_and_their_hats() -> None:
    band = accel.Band(0.53, 0.03)
    assert accel.envelope_nodes(band, 1).tolist() == [band.sigma0]
    three = accel.envelope_nodes(band, 3)
    assert three[1] == pytest.approx(band.sigma0)
    assert three[2] - three[0] == pytest.approx(6.0 * band.s_sigma)
    nine = accel.envelope_nodes(band, 9)
    assert nine[0] == pytest.approx(band.sigma_lo)
    assert nine[-1] == pytest.approx(band.sigma_hi)
    assert accel.envelope_nodes(accel.Band(0.53), 5).tolist() == [1.0 / 0.53]


def test_l6_is_a_stub_until_asked_for() -> None:
    with pytest.raises(accel.LevelNotAvailable):
        accel.l6_coarse_detector()


L5_MONO = frozenset({"L2", "L4", "L5"})


def test_l5_per_emitter_is_the_replay_shifted_and_tilted() -> None:
    """Complex, so the tilt's sign and piston count too. Over the scene's emitter range; a planted tan-for-sin tilt is
    what set the far S-S edge at 7e-4 before (``EmitterRays.beam``)."""
    scene = bs.s_ts(133.0)
    plan = plan_job(scene, JobConfig(field_n=128, det_n=128, levels=L5_MONO, surface_model="straight"))
    assert plan.field_tilt_rad <= bs.INPUT_TILT_LIMIT
    for arm in plan.arms:
        assert np.max(np.abs(arm.l5.j - arm.l5.j_rays)) < 1e-3  # centroids against rays, J = 1 − L/f = −2.6
        assert arm.l5.j[0, 0] == pytest.approx(1.0 - 360.0 / 100.0, abs=2e-3)
    rows = l5_validity(plan, (0.5, 1.0))
    assert len(rows) == 6
    assert max(r["rel_l2"] for r in rows) < 1e-4
    assert not any(r["nyquist"] for r in rows)


def test_l5_job_against_brute_force() -> None:
    """S-S at u = 1.5, the rule's M. No replay at all, and the sum agrees with every emitter replayed."""
    scene = bs.s_s(bs.d_for_u_um(1.5, 0.2))
    grid = {"field_n": 128, "det_n": 128, "m": (23, 3), "surface_model": "straight"}
    brute = run_scene(scene, JobConfig(**grid))
    fast = run_scene(scene, JobConfig(levels=L5_MONO, **grid))
    assert fast.n_replays == 0
    assert brute.n_replays == 2 * (23 * 3 - 1)
    assert mt.rel_l2(fast.intensity, brute.intensity) < 2e-4
    assert mt.rel_l2(fast.mutual[(0, 1)], brute.mutual[(0, 1)]) < 2e-3


def test_l5_with_the_spectrum() -> None:
    """S-TS: L5 on L1 + L3 and on L0, against L0, at the rule's N_σ and a shear where τ_ab matters."""
    scene = bs.s_ts(400.0, bs.delta_t_for_opd_mm(4.0, 400.0))
    grid = {"field_n": 128, "det_n": 128, "m": (9, 3), "surface_model": "straight"}
    brute = run_scene(scene, JobConfig(**grid))
    on_l0 = run_scene(scene, JobConfig(levels=L5_MONO, **grid))
    on_lut = run_scene(scene, JobConfig(levels=L1_RAW | {"L5"}, n_env=1, **grid))
    assert mt.rel_l2(on_l0.mutual[(0, 1)], brute.mutual[(0, 1)]) < 2e-3
    assert mt.rel_l2(on_lut.intensity, brute.intensity) < 5e-3


def test_l5_with_a_wrong_j_is_caught() -> None:
    """Plan line 286's control on the balanced scene, where area V is 1 for all of them: the walked beam shows in the
    intensity. J × 0 is F41's defect of no beam shift; with J × 0.5 half of it."""
    scene = bs.s_w_lowtilt()
    grid = {"field_n": 256, "det_n": 256, "surface_model": "straight", "levels": L5_MONO}
    brute = run_scene(scene, JobConfig(field_n=256, det_n=256, surface_model="straight"))
    good = run_scene(scene, JobConfig(**grid))
    assert good.n_replays == 0
    assert mt.rel_l2(good.intensity, brute.intensity) < 1e-3
    assert mt.rel_l2(run_scene(scene, JobConfig(l5_j_scale=0.5, **grid)).intensity, brute.intensity) > 5e-3
    assert mt.rel_l2(run_scene(scene, JobConfig(l5_j_scale=0.0, **grid)).intensity, brute.intensity) > 5e-3


def test_the_sign_of_j_shows_a_quarter_wave_off_an_integer_frame() -> None:
    """On the symmetric emitter grid at a whole number of wavelengths the mutual term is stationary, and J × −1 reads
    under the limit. A quarter wave off, it does not (p0-v-space R6)."""
    near = bs.s_s(bs.d_for_u_um(1.5, 0.2))
    grid = {"field_n": 128, "det_n": 128, **FAST}
    brute = run_scene(near, JobConfig(**grid))
    wrong = run_scene(near, JobConfig(levels=L5_MONO, l5_j_scale=-1.0, **grid))
    assert mt.rel_l2(wrong.intensity, brute.intensity) < 5e-3
    control = {title: run for title, _, run in e2.negative_controls("S-S")}["L5 J×−1, d + λ/4"]
    caught, observed = control()
    assert caught, observed


def test_l5_refuses_a_j_the_beam_rays_contradict(monkeypatch: pytest.MonkeyPatch) -> None:
    """J from the centroids against J from the rays, at run time: a beam clipped on one side moves its centroid and
    every emitter's shift with it. Before this only a unit test read ``j_rays``."""
    scene = bs.s_ts(133.0)
    grid = JobConfig(field_n=128, det_n=128, levels=L5_MONO, surface_model="straight")
    real = accel.centroid

    def stretched(field) -> tuple[float, float] | None:
        found = real(field)
        return None if found is None else (1.01 * found[0], found[1])

    monkeypatch.setattr(accel, "centroid", stretched)
    with pytest.raises(accel.LevelNotAvailable, match="rays"):
        plan_job(scene, grid)
    monkeypatch.setattr(accel, "centroid", real)
    plan = plan_job(scene, replace(grid, l5_j_scale=-1.0))  # a planted scale is the control's, not a disagreement
    assert plan.arms[0].l5.shift_mm is not None


def test_a_recomputed_case_keeps_its_adopted_l5(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """``--accuracy`` rebuilds an entry from the checkpoints; a final that took L5 must not fall back to L0 unnoticed,
    and one whose grid moved under the measurement must say so."""
    case = e2.scene_cases("S-S")[1]
    measured = {
        "label": case.label,
        "passed": True,
        "config": {"field_n": 512, "levels": ["L2", "L4", "L5"]},
        "l5_row": {"m": [15, 3], "score": {}, "wall_s": 1.0},
        "i_rel_l2": 1e-5,
        "v_usage": 1e-3,
        "v_max_err": 1e-5,
    }
    prior = {"label": case.label, "chosen": {"l5": True}, "final": measured["config"], "final_row": {}}
    written: list[dict] = []
    rebuilt = {"label": case.label, "chosen": {}, "final": {"field_n": 512, "levels": ["L2", "L4"]}, "final_row": {}}
    monkeypatch.setattr(e2, "load_detail", lambda name: {"cases": [prior], "l5": {case.label: measured}})
    monkeypatch.setattr(e2, "protocol_case", lambda name, c, ckpt: dict(rebuilt))
    monkeypatch.setattr(e2, "write_scene_result", lambda name, detail: written.append(detail))
    monkeypatch.setattr(common, "checkpoint", lambda exp: None)
    monkeypatch.setattr(common, "cpu_slots", lambda n: contextlib.nullcontext())
    e2.run_accuracy("S-S", case.index)
    entry = written[0]["cases"][0]
    assert entry["chosen"]["l5"] is True
    assert entry["final"] == measured["config"]
    assert entry["final_row"]["change"]["i_rel_l2"] == 1e-5
    rebuilt["final"] = {"field_n": 256, "levels": ["L2", "L4"]}
    with pytest.raises(SystemExit, match="another grid"):
        e2.run_accuracy("S-S", case.index)


def test_thin_lens_control_reads_the_intensity_against_the_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-L: V moves 0.82 %, inside its ±2 %, and the intensity 1.4e-2, past its limit: V alone cannot catch this defect.
    On a small base grid, so that the test runs the control itself and its reading of both."""
    case = e2.scene_cases("S-L")[0]
    small = JobConfig(field_n=256, det_n=256, surface_model="straight")
    monkeypatch.setattr(e2, "base_config", lambda scene, rule_m: small)
    monkeypatch.setattr(e2, "_base_run", lambda *a: ({}, e2.Maps.of(run_scene(case.scene, small))))
    monkeypatch.setattr(e2, "load_detail", lambda name: {"cases": []})
    monkeypatch.setattr(common, "checkpoint", lambda exp: None)
    control = {title: run for title, _, run in e2.negative_controls("S-L")}["렌즈 팔에 얇은 렌즈 모델, 세기와 V"]
    caught, observed = control()
    assert caught, observed
    assert "세기" in observed


def test_l5_refuses_a_path_it_does_not_model() -> None:
    scene = bs.s_ts(133.0)
    narrowed = replace(scene, parts=tuple(replace(p, radius_mm=6.0) if p.id == "Ta2" else p for p in scene.parts))
    with pytest.raises(accel.LevelNotAvailable, match="iris"):
        plan_job(narrowed, JobConfig(field_n=128, det_n=128, m=(3, 3), levels=L5_MONO, surface_model="straight"))


def test_l5_stays_out_of_every_other_jobs_key() -> None:
    """A checkpoint keyed before L5 existed stays valid: the key of a job without it did not change."""
    plain = JobConfig(field_n=256, det_n=256, surface_model="straight").key()
    assert "l5_j_scale" not in plain
    assert "l3_rule" not in plain
    with_l5 = JobConfig(field_n=256, det_n=256, surface_model="straight", levels=L5_MONO, l5_j_scale=0.5).key()
    assert with_l5["l5_j_scale"] == 0.5
    assert "L5" in with_l5["levels"]


def test_unknown_levels_and_defects_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown levels"):
        JobConfig(levels=frozenset({"L9"}))
    with pytest.raises(ValueError, match="unknown defect"):
        JobConfig(defect="nope")
    with pytest.raises(ValueError, match="unknown defect"):
        JobConfig(defect="no_window+nope")
    both = JobConfig(defect="d_max_spread_cap+no_window")
    assert both.has_defect("no_window") and both.has_defect("d_max_spread_cap")
    assert not JobConfig().has_defect("no_window")
    with pytest.raises(ValueError, match="sit on top of L1"):
        JobConfig(levels=frozenset({"L3"}))


def test_detector_matches_the_scene_and_keeps_its_centre_pixel() -> None:
    scene = bs.s_t()
    det = detector_of(scene)
    assert det.nx == 512
    assert det.dx == pytest.approx(12.0 / 512)
    xs, _ = det.axes_xy()
    assert xs[256] == 0.0
    coarse = detector_of(scene, 256)
    assert coarse.axes_xy()[0][128] == 0.0


def test_reference_keeps_a_short_rayleigh_range() -> None:
    """S-W′: z_R = 948 mm grows w from 0.4 to 0.4195 mm at L = 300 (G21); the model's width has it."""
    scene = bs.s_w_lowtilt()
    model = rf.UnfoldedScene(scene)
    maps = model.pixel_maps(64, 1, 1)
    image = maps.arm_intensity[0]
    x = (np.arange(64) - 32) * maps.dx_mm
    profile = image.sum(axis=0) / image.sum()
    w = 2.0 * math.sqrt(float(profile @ (x * x)) - float(profile @ x) ** 2)
    assert w == pytest.approx(0.4 * math.sqrt(1.0 + (300.0 / 948.3) ** 2), rel=2e-3)
    assert maps.v_map[32, 32] == pytest.approx(1.0, abs=1e-12)


def test_common_is_imported_first_for_the_paths() -> None:
    assert math.isfinite(common.REPO.stat().st_mtime)
