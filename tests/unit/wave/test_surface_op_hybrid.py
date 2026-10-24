"""a3 hybrid surface operator (wave/surface_op/hybrid.py): probe selection between a1 and a2, N3 fallback."""

from __future__ import annotations

import importlib
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import RayBundle
from optray.contracts.wave_types import A3_PROBE_GRID, A3_RMS_THRESHOLD_WAVES, Field, pilot_from_waist
from optray.trace.tracer import trace
from optray.wave.surface_op import hybrid, inverse_aim, s_rule, thin
from optray.wave.surface_op.hybrid import build_operator

_DATA = Path(__file__).resolve().parents[2] / "data"
OP = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["operator"]
WL_UM = OP["a2_vs_traced"]["lambda_um"]
GRID = 64
STRONG_FILL_MM = OP["a1_negative_control"]["fill_diameter_mm"]
WEAK_W_MM = OP["weak_surface"]["w_mm"]
BLOCKING_APERTURE = zt.Aperture("circ", 0.0, 1.0, 1.0, 10.0, 0.0, False)
SAME_RESULT_TOL = 1e-6  # the hybrid returns exactly the chosen operator's field (same code, same input)


def _entry(key):
    module, _, name = ENTRYPOINTS[key].partition(":")
    return getattr(importlib.import_module(module), name)


class _Lens:
    def __init__(self, part, index, system_edit=None, free_chief=False, from_previous=False):
        result = _entry("load_zmx")(_DATA / "zmx" / f"{part}.zmx")
        assert result.ok, result.message
        self.system = result.system if system_edit is None else system_edit(result.system)
        self.glass = _entry("default_glass_provider")()
        self.index = index
        self.frame = _entry("surface_frames")(self.system)[index]
        m = np.asarray(self.frame.matrix)
        bundle = RayBundle(pos=(m[:3, 3] - m[:3, 2])[None, :], dir=m[:3, 2][None, :], wl_um=WL_UM, surface_index=index)
        traced = replace(self.system, surfaces=tuple(replace(s, apertures=()) for s in self.system.surfaces))
        self.chief = trace(traced if free_chief else self.system, bundle, self.glass, start_surface=index)
        if from_previous:
            # the beam leaves the previous surface vertex along its axis and meets this surface off its vertex
            prev = np.asarray(_entry("surface_frames")(self.system)[index - 1].matrix)
            start = RayBundle(pos=prev[:3, 3][None, :], dir=prev[:3, 2][None, :], wl_um=WL_UM, surface_index=index - 1)
            self.chief = trace(traced, start, self.glass, start_surface=index - 1)
            z = self.chief.dir[1, 0]
            ex = m[:3, 0] - (m[:3, 0] @ z) * z
            ex /= np.linalg.norm(ex)
            frame = np.eye(4)
            frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = ex, np.cross(z, ex), z, self.chief.pos[2, 0]
            self.frame = type(self.frame)(tuple(tuple(float(v) for v in row) for row in frame))
        self.n_in = self.glass.indices(self.system, WL_UM)[index - 1]

    def field(self, amp_fn, half_width):
        d = 2.0 * half_width / GRID
        c = (np.arange(GRID) - GRID // 2) * d
        x, y = np.meshgrid(c, c)
        u = amp_fn(x, y).astype(np.complex64)
        return Field(
            u=u,
            dx=d,
            dy=d,
            wl0_um=WL_UM,
            n=self.n_in,
            s_mm=0.0,
            representation="plane",
            ref_Q=None,
            ref_R=None,
            frame=self.frame,
        )

    def gaussian(self, w):
        return self.field(lambda x, y: np.exp(-(x * x + y * y) / (w * w)), 4.0 * w)

    def curved(self, w, s_waist_mm, half_width=None, n_grid=GRID, w0=None):
        """Gaussian ``sphere_quad`` field of width ``w`` about the pilot of a waist (``w0``, ``s_waist_mm``)."""
        d = 2.0 * (half_width or 4.0 * w) / n_grid
        c = (np.arange(n_grid) - n_grid // 2) * d
        x, y = np.meshgrid(c, c)
        pilot = pilot_from_waist((w0 or w,) * 2, (s_waist_mm, s_waist_mm), 0.0, self.n_in, WL_UM, self.frame)
        field = Field(
            u=np.exp(-(x * x + y * y) / (w * w)).astype(np.complex64),
            dx=d,
            dy=d,
            wl0_um=WL_UM,
            n=self.n_in,
            s_mm=0.0,
            representation="sphere_quad",
            ref_Q=pilot.Q,
            ref_R=None,
            frame=self.frame,
        )
        return field, pilot

    def filled(self, diameter):
        radius = 0.5 * diameter
        return self.field(lambda x, y: (np.hypot(x, y) <= radius).astype(float), 1.25 * radius)

    def pilot(self, field, w):
        return pilot_from_waist((w, w), (0.0, 0.0), 0.0, self.n_in, WL_UM, self.frame)

    def operator(self, **kw):
        return build_operator(self.system, self.glass, self.chief, self.index, WL_UM, **kw)


def _run(lens, field, w, **kw):
    op = lens.operator(**kw)
    return op, op(field, lens.pilot(field, w))


def test_contract_entrypoint_and_probe_constants():
    assert ENTRYPOINTS["surface_op.hybrid"] == "optray.wave.surface_op.hybrid:build_operator"
    assert (A3_PROBE_GRID, A3_RMS_THRESHOLD_WAVES) == (32, 1.0 / 50.0)
    assert A3_RMS_THRESHOLD_WAVES == OP["weak_surface"]["tol_rms_waves"]


def test_weak_surface_selects_a1():
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    op, result = _run(lens, field, WEAK_W_MM)
    assert (op.model, op.selection) == ("thin", "thin")
    assert op.probe_rms_waves <= A3_RMS_THRESHOLD_WAVES
    expected = thin.build_operator(lens.system, lens.glass, lens.chief, 1, WL_UM)(field, lens.pilot(field, WEAK_W_MM))
    np.testing.assert_allclose(result.field.u, expected.field.u, rtol=0, atol=SAME_RESULT_TOL)


def test_strong_surface_selects_a2():
    lens = _Lens("AL100200G", 1)
    field = lens.filled(STRONG_FILL_MM)
    op, result = _run(lens, field, 0.5 * STRONG_FILL_MM)
    assert (op.model, op.selection) == ("ray", "ray")
    assert op.probe_rms_waves > A3_RMS_THRESHOLD_WAVES
    expected = inverse_aim.build_operator(lens.system, lens.glass, lens.chief, 1, WL_UM)(
        field, lens.pilot(field, 0.5 * STRONG_FILL_MM)
    )
    np.testing.assert_allclose(result.field.u, expected.field.u, rtol=0, atol=SAME_RESULT_TOL)


def test_same_surface_switches_with_the_beam_size():
    """AL100200G S1: a narrow beam sees a weak surface (a1), the filled pupil a strong one (a2)."""
    lens = _Lens("AL100200G", 1)
    op = lens.operator()
    narrow = lens.gaussian(WEAK_W_MM)
    op(narrow, lens.pilot(narrow, WEAK_W_MM))
    assert op.selection == "thin"
    wide = lens.filled(STRONG_FILL_MM)
    op(wide, lens.pilot(wide, 0.5 * STRONG_FILL_MM))
    assert op.selection == "ray"


def test_model_is_ray_before_the_first_call():
    assert _Lens("LA1131", 1).operator().model == "ray"


def test_decision_is_cached_per_beam(monkeypatch):
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    pilot = lens.pilot(field, WEAK_W_MM)
    calls = []
    original = hybrid._rms_waves
    monkeypatch.setattr(hybrid, "_rms_waves", lambda a, b: calls.append(1) or original(a, b))
    op = lens.operator()
    op(field, pilot)
    op(field, pilot)
    assert len(calls) == 1


def test_element_mode_uses_a2():
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    op, result = _run(lens, field, WEAK_W_MM, end_surface_index=2)
    assert op.selection == "ray" and "element" in op.selection_reason
    assert result.field.n == lens.glass.indices(lens.system, WL_UM)[2]


def _obstruct_s1(system):
    surfaces = list(system.surfaces)
    surfaces[1] = replace(surfaces[1], apertures=(BLOCKING_APERTURE,))
    return replace(system, surfaces=tuple(surfaces))


def test_vignetted_chief_falls_back_to_a2():
    """N3: a1 rejects a blocked chief ray, a2 re-traces it without apertures and accepts it; the weak
    LA1131 S1 that would otherwise take a1 is served by a2."""
    lens = _Lens("LA1131", 1, _obstruct_s1)
    assert not lens.chief.valid[0]
    with pytest.raises(ValueError, match="chief"):
        thin.build_operator(lens.system, lens.glass, lens.chief, 1, WL_UM)
    field = lens.gaussian(WEAK_W_MM)
    op, result = _run(lens, field, WEAK_W_MM)
    assert (op.model, op.selection, op.probe_rms_waves) == ("ray", "ray", None)
    assert "vignetted" in op.selection_reason
    assert "energy_loss" in [code for code, _ in result.warnings]


def test_validation_errors_come_from_a2():
    lens = _Lens("LA1131", 1)
    with pytest.raises(ValueError, match="out_s_mm"):
        lens.operator(out_s_mm=-5.0)
    with pytest.raises(ValueError, match="n_rays"):
        lens.operator(n_rays=2)


def test_s_rule_is_shared_and_reexported():
    assert inverse_aim.chief_hit_s is s_rule.chief_hit_s and inverse_aim.check_out_s is s_rule.check_out_s
    assert "surface_op.inverse_aim" not in Path(thin.__file__).read_text(encoding="utf-8")


def _true_rms(lens, field, pilot):
    """a1 against a2 (ray grid = field grid) on the actual field, in waves."""
    thin_op = thin.build_operator(lens.system, lens.glass, lens.chief, lens.index, WL_UM)
    ray_op = inverse_aim.build_operator(lens.system, lens.glass, lens.chief, lens.index, WL_UM, n_rays=field.u.shape[0])
    return hybrid._rms_waves(thin_op(field, pilot).field, ray_op(field, pilot).field)


@pytest.mark.parametrize(
    ("part", "index", "w", "s_waist"),
    [("MPD124-M01", 2, 1.0, -30.0), ("MPD124-M01", 2, 1.0, 30.0), ("LA1131", 1, 1.0, -10.0)],
    ids=["oap-diverging", "oap-converging", "lens-r10"],
)
def test_curved_input_is_probed_with_its_curvature(part, index, w, s_waist):
    """I4 R2 #1: the probe keeps ref_Q, so a beam whose true a1-vs-a2 RMS exceeds lambda/50 selects a2."""
    w0 = 0.01  # small waist: the plane sits in the far field, R ~ |s_waist|
    lens = _Lens(part, index, free_chief=True, from_previous=part == "MPD124-M01")
    field, pilot = lens.curved(w, s_waist, w0=w0)
    assert _true_rms(lens, field, pilot) > A3_RMS_THRESHOLD_WAVES
    op = lens.operator()
    op(field, pilot)
    assert op.selection == "ray" and op.probe_rms_waves > A3_RMS_THRESHOLD_WAVES


def test_probe_covers_the_beam_not_the_window():
    """I4 R2 #2: LA1131 S1, w = 2 mm in a +-64 mm window (true RMS 0.071) must select a2."""
    lens = _Lens("LA1131", 1)
    field, pilot = lens.curved(2.0, 0.0, half_width=64.0, n_grid=256)
    assert _true_rms(lens, field, pilot) > A3_RMS_THRESHOLD_WAVES
    op = lens.operator()
    op(field, pilot)
    assert op.selection == "ray"


def test_decision_is_the_same_on_preview_and_full_grids():
    """I4 R2 #3: the same beam on a 256^2 and a 512^2 grid (and a different window) gives one decision."""
    lens = _Lens("LA1131", 1)
    seen = []
    for n_grid, half in [(256, 8.0), (512, 8.0), (256, 64.0), (512, 128.0)]:
        field, pilot = lens.curved(1.0, -50.0, half_width=half, n_grid=n_grid)
        op = lens.operator()
        op(field, pilot)
        seen.append((op.selection, op.probe_rms_waves))
    assert len({s for s, _ in seen}) == 1
    rms = [r for _, r in seen]
    assert max(rms) - min(rms) <= 0.25 * max(rms)


def test_call_time_a1_refusal_falls_back_to_a2():
    """I4 R2 #5: a field tilted 1e-7 rad off the chief is refused by a1 but served by a2."""
    lens = _Lens("LA1131", 1)
    m = np.array(lens.frame.matrix, dtype=float)
    m[:3, 2] = [0.0, -1e-7, 1.0]
    m[:3, 2] /= np.linalg.norm(m[:3, 2])
    tilted = type(lens.frame)(tuple(tuple(float(v) for v in row) for row in m))
    field = replace(lens.gaussian(WEAK_W_MM), frame=tilted)
    pilot = pilot_from_waist((WEAK_W_MM,) * 2, (0.0, 0.0), 0.0, lens.n_in, WL_UM, tilted)
    op = lens.operator()
    op(field, pilot)
    assert op.selection == "ray" and "refused" in op.selection_reason


PROBE_TRUE_TOL_REL = 0.10  # the beam-support probe reads the full-field a1-vs-a2 RMS within 10 %


@pytest.mark.parametrize(("w", "s_waist"), [(1.0, -30.0), (1.0, -10.0), (2.0, 0.0)], ids=["r30", "r10", "w2"])
def test_probe_rms_matches_the_full_field_rms(w, s_waist):
    """I4 R2 re-review: the probe must not cut off the beam tail where the a1 error is largest. LA1131 S1,
    R = 30 mm has a true RMS just above lambda/50 and must select a2."""
    lens = _Lens("LA1131", 1)
    field, pilot = lens.curved(w, s_waist, w0=0.01 if s_waist else None)
    true = _true_rms(lens, field, pilot)
    op = lens.operator()
    op(field, pilot)
    assert op.probe_rms_waves == pytest.approx(true, rel=PROBE_TRUE_TOL_REL)
    if s_waist == -30.0:
        assert true > A3_RMS_THRESHOLD_WAVES and op.selection == "ray"


# --- probe-decision reuse (W6 lane perf-surfaceop, row 4a) -------------------------------------------

REPLAY_TOL_REL = 1e-6  # a cached decision and maps vs a fresh hybrid on the same input


@pytest.fixture
def work(monkeypatch):
    """Probe RMS evaluations, a2 traces and a1 OPL evaluations, by kind."""
    calls: list[str] = []
    rms, trace_, opl = hybrid._rms_waves, inverse_aim.InverseAimOperator._trace, thin._ThinOperator._opl
    monkeypatch.setattr(hybrid, "_rms_waves", lambda a, b: calls.append("rms") or rms(a, b))
    monkeypatch.setattr(inverse_aim.InverseAimOperator, "_trace", lambda s, *a: calls.append("trace") or trace_(s, *a))
    monkeypatch.setattr(thin._ThinOperator, "_opl", lambda s, *a: calls.append("opl") or opl(s, *a))
    return calls


def _tilted(field, step):
    c = (np.arange(field.u.shape[1]) - field.u.shape[1] // 2) * step
    return replace(field, u=(field.u * np.exp(1j * c)[None, :]).astype(np.complex64))


def _same(got, want):
    u, v = got.field.u.astype(np.complex128), want.field.u.astype(np.complex128)
    assert np.max(np.abs(u - v)) <= REPLAY_TOL_REL * np.max(np.abs(v))
    assert got.field.frame.matrix == want.field.frame.matrix and got.field.n == want.field.n


@pytest.mark.parametrize(("part", "w"), [("LA1131", WEAK_W_MM), ("AL100200G", 0.5 * STRONG_FILL_MM)], ids=["a1", "a2"])
def test_a_new_envelope_is_probed_afresh_and_decides_as_a_fresh_hybrid(work, part, w):
    """Row 4a, a3: the build's own input reuses its decision (no probe). A tilted envelope is probed afresh on its
    own support (its decision is never assumed from another input): selection, probe RMS and field equal a fresh
    hybrid's exactly."""
    lens = _Lens(part, 1)
    field = lens.gaussian(w) if part == "LA1131" else lens.filled(STRONG_FILL_MM)
    pilot = lens.pilot(field, w)
    op = lens.operator()
    op(field, pilot)
    work.clear()
    op(field, pilot)
    assert "rms" not in work
    for step in (0.2, 0.6):
        other = _tilted(field, step)
        work.clear()
        res = op(other, pilot)
        assert "rms" in work
        fresh = lens.operator()
        _same(res, fresh(other, pilot))
        assert (op.selection, op.probe_rms_waves) == (fresh.selection, fresh.probe_rms_waves)


def test_probe_grid_and_decision_do_not_depend_on_the_call_history(monkeypatch):
    """I6 R1 L5: the probe grid is a function of the input alone. A beam probed on a fresh operator and the same
    beam probed after a near-identical one (support half-widths within 1e-6, the old snapping window) get the same
    probe half-widths, probe RMS and selection."""
    grids = []
    original = hybrid._probe_field
    monkeypatch.setattr(hybrid, "_probe_field", lambda f, hx, hy: grids.append((hx, hy)) or original(f, hx, hy))
    lens = _Lens("LA1131", 1)

    def beam(w):
        return lens.field(lambda x, y: np.exp(-(x * x + y * y) / (w * w)), 4.0 * WEAK_W_MM)

    target, near = beam(WEAK_W_MM), beam(WEAK_W_MM * (1.0 + 3e-7))
    pilot = lens.pilot(target, WEAK_W_MM)
    fresh = lens.operator()
    fresh(target, pilot)
    alone = (grids[-1], fresh.probe_rms_waves, fresh.selection)
    after = lens.operator()
    after(near, pilot)
    near_grid = grids[-1]
    after(target, pilot)
    assert near_grid != alone[0]  # premise: the neighbour has its own (slightly different) support
    assert (grids[-1], after.probe_rms_waves, after.selection) == alone


def test_a_new_support_is_probed_with_fresh_maps(work):
    """Row 4a fallback, a3: a beam of another size needs another probe grid, so the probe operators trace and
    evaluate afresh, and the result equals a fresh hybrid (the build's decision is not reused)."""
    lens = _Lens("AL100200G", 1)
    op = lens.operator()
    narrow = lens.gaussian(WEAK_W_MM)
    op(narrow, lens.pilot(narrow, WEAK_W_MM))
    wide = lens.filled(STRONG_FILL_MM)
    work.clear()
    res = op(wide, lens.pilot(wide, 0.5 * STRONG_FILL_MM))
    assert {"rms", "trace", "opl"} <= set(work) and op.selection == "ray"
    _same(res, lens.operator()(wide, lens.pilot(wide, 0.5 * STRONG_FILL_MM)))


def test_decision_cache_is_bounded():
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    pilot = lens.pilot(field, WEAK_W_MM)
    op = lens.operator()
    for k in range(hybrid.DECISION_CACHE_SIZE + 3):
        op(_tilted(field, 0.01 * (k + 1)), pilot)
    assert op.decisions_cached == hybrid.DECISION_CACHE_SIZE
    assert op.map_nbytes > 0


def test_concurrent_calls_match_a_fresh_hybrid():
    """Sessions replay from worker threads: concurrent calls with several envelopes each return a fresh
    hybrid's field for that input."""
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    pilot = lens.pilot(field, WEAK_W_MM)
    jobs = [_tilted(field, step) for step in (0.0, 0.1, 0.3, 0.5)] * 3
    want = [lens.operator()(f, pilot) for f in jobs]
    op = lens.operator()
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda f: op(f, pilot), jobs))
    for g, w in zip(got, want, strict=True):
        _same(g, w)


@pytest.mark.parametrize(("part", "w"), [("LA1131", WEAK_W_MM), ("AL100200G", 0.5 * STRONG_FILL_MM)], ids=["a1", "a2"])
def test_map_energy_ratio_is_the_chosen_operators(part, w):
    """Contract v1.12: the hybrid reports ``map_energy_ratio`` of the operator it chose (a1 or a2)."""
    lens = _Lens(part, 1)
    field = lens.gaussian(w) if part == "LA1131" else lens.filled(STRONG_FILL_MM)
    pilot = lens.pilot(field, w)
    op = lens.operator()
    res = op(field, pilot)
    chosen = (thin if op.selection == "thin" else inverse_aim).build_operator(
        lens.system, lens.glass, lens.chief, 1, WL_UM
    )
    assert res.diagnostics["map_energy_ratio"] == chosen(field, pilot).diagnostics["map_energy_ratio"]


# --- W7 review M1 / L6: per-call decisions, a2-probe failures --------------------------------------------------------

EVENT_WAIT_S = 30.0  # deadlock guard of the forced interleaving only (never a timing assert)


class _Recording:
    """A stand-in a1/a2 operator: records which thread ran it and returns its own name."""

    def __init__(self, name, ran):
        self.name, self.ran = name, ran

    def __call__(self, field, pilot):
        self.ran.append((threading.current_thread().name, self.name))
        return self.name


def test_each_concurrent_call_runs_its_own_decision(monkeypatch):
    """W7 M1: two threads call one single-surface hybrid; A decides a1, B decides a2. The interleaving is forced
    with events: B stores its decision in the shared ``selection`` attribute after A stored its own and before A
    picks its operator. Each call must still run the model it decided (``selection`` is informational only)."""
    ran: list[tuple[str, str]] = []
    op = hybrid.HybridOperator(_Recording("ray", ran), _Recording("thin", ran), object(), 1, "")
    decided = {"A": ("thin", 0.001, "forced a1"), "B": ("ray", 0.5, "forced a2")}
    monkeypatch.setattr(op, "_decide", lambda field, pilot: decided[threading.current_thread().name])
    a_stored, b_stored = threading.Event(), threading.Event()
    slot = {"value": op.selection}

    def get_selection(self):
        return slot["value"]

    def set_selection(self, value):
        name = threading.current_thread().name
        if name == "B":
            assert a_stored.wait(EVENT_WAIT_S)
        slot["value"] = value
        if name == "A":
            a_stored.set()
            assert b_stored.wait(EVENT_WAIT_S)
        elif name == "B":
            b_stored.set()

    monkeypatch.setattr(hybrid.HybridOperator, "selection", property(get_selection, set_selection), raising=False)
    results = {}
    threads = [threading.Thread(target=lambda n=n: results.update({n: op(None, None)}), name=n) for n in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(EVENT_WAIT_S)
    assert sorted(ran) == [("A", "thin"), ("B", "ray")]
    assert results == {"A": "thin", "B": "ray"}


def test_an_a2_probe_failure_is_neither_blamed_on_a1_nor_cached():
    """W7 L6: when the probe a2 raises (the probe a1 worked), the call goes to a2, which reports its own error;
    the reason names the a2 probe, not "a1 refused", and nothing is cached, so the next call probes again."""
    ran: list[tuple[str, str]] = []
    probes: list[int] = []

    class _ThinProbe:
        def __call__(self, field, pilot):
            return type("R", (), {"field": field})()

    def failing_probe(field, pilot):
        probes.append(1)
        raise ValueError("probe chief failed")

    op = hybrid.HybridOperator(_Recording("ray", ran), _ThinProbe(), failing_probe, 1, "")
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    pilot = lens.pilot(field, WEAK_W_MM)
    for _ in range(2):
        assert op(field, pilot) == "ray"
        assert op.selection == "ray" and "a2 probe" in op.selection_reason and "a1" not in op.selection_reason
    assert len(probes) == 2 and op.decisions_cached == 0


def test_an_a1_refusal_is_still_cached_and_named():
    """W7 L6 counterpart: a probe a1 that refuses the field decides a2 with the "a1 refused" reason, cached as
    before (the a1 refusal is a property of the plane, not of a failing probe)."""
    ran: list[tuple[str, str]] = []
    refusals: list[int] = []

    def refusing_thin(field, pilot):
        refusals.append(1)
        raise ValueError("field z is not the chief ray")

    op = hybrid.HybridOperator(_Recording("ray", ran), refusing_thin, lambda f, p: None, 1, "")
    lens = _Lens("LA1131", 1)
    field = lens.gaussian(WEAK_W_MM)
    pilot = lens.pilot(field, WEAK_W_MM)
    for _ in range(2):
        assert op(field, pilot) == "ray"
        assert op.selection_reason.startswith("a1 refused at call")
    assert len(refusals) == 1 and op.decisions_cached == 1
