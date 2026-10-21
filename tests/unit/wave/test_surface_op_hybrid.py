"""a3 hybrid surface operator (wave/surface_op/hybrid.py): probe selection between a1 and a2, N3 fallback."""

from __future__ import annotations

import importlib
import tomllib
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
    def __init__(self, part, index, system_edit=None):
        result = _entry("load_zmx")(_DATA / "zmx" / f"{part}.zmx")
        assert result.ok, result.message
        self.system = result.system if system_edit is None else system_edit(result.system)
        self.glass = _entry("default_glass_provider")()
        self.index = index
        self.frame = _entry("surface_frames")(self.system)[index]
        m = np.asarray(self.frame.matrix)
        bundle = RayBundle(pos=(m[:3, 3] - m[:3, 2])[None, :], dir=m[:3, 2][None, :], wl_um=WL_UM, surface_index=index)
        self.chief = trace(self.system, bundle, self.glass, start_surface=index)
        self.n_in = self.glass.indices(self.system, WL_UM)[index - 1]

    def field(self, amp_fn, half_width):
        d = 2.0 * half_width / GRID
        c = (np.arange(GRID) - GRID // 2) * d
        x, y = np.meshgrid(c, c)
        u = amp_fn(x, y).astype(np.complex64)
        return Field(
            u=u, dx=d, dy=d, wl0_um=WL_UM, n=self.n_in, s_mm=0.0, representation="plane", ref_Q=None, ref_R=None,
            frame=self.frame,
        )

    def gaussian(self, w):
        return self.field(lambda x, y: np.exp(-(x * x + y * y) / (w * w)), 4.0 * w)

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
