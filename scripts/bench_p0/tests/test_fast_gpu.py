"""Tests of proto/fast_gpu.py, the WGSL shaders and scripts/make_gpu_reference.py (lane sheet row p0-wgsl).

Run: ``uv run pytest scripts/bench_p0/tests/test_fast_gpu.py -n 1``. Everything on the GPU goes through
``common.gpu_exclusive()``. Limits here are the plan's or E5's measured margins, never wall-clock speed.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import common
import numpy as np
import pytest
from proto import fast_gpu as fg

from optray.contracts.optics_types import RayBundle
from optray.contracts.zmx_types import make_surface
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx
from tests.data import bench_scenes as bs

_spec = importlib.util.spec_from_file_location("make_gpu_reference", common.REPO / "scripts" / "make_gpu_reference.py")
make_ref = importlib.util.module_from_spec(_spec)
sys.modules["make_gpu_reference"] = make_ref
_spec.loader.exec_module(make_ref)

WL = 0.5876


@pytest.fixture(scope="module")
def device():
    with common.gpu_exclusive():
        yield fg.acquire_device()


def gpu_trace(device, table, pos, direction, **kwargs):
    """Run the tracer, returning (events, counters, segments)."""
    options = {
        "max_rays": max(4 * len(pos), 1024),
        "max_segments": 4096,
        "max_events": 64 * len(pos) + 1024,
        "max_depth": 32,
    }
    n_display = kwargs.pop("n_display", 0)
    n0 = kwargs.pop("n0", 1.0)
    section0 = kwargs.pop("section0", fg.AIR)
    options.update(kwargs)
    with common.gpu_exclusive():
        tracer = fg.FastTracer(device, **options)
        tracer.set_table(table)
        tracer.set_rays(pos, direction, n_display=n_display, n0=n0, section0=section0)
        tracer.run()
        return tracer.read_events(), tracer.read_counters(), tracer.read_segments()


# ---- layout -------------------------------------------------------------------


def test_struct_layouts_follow_the_wgsl_rules():
    assert fg.surface_dtype("f32").itemsize == 256
    assert fg.ray_dtype("f32").itemsize == 48
    assert fg.event_dtype("f32").itemsize == 48
    assert fg.params_dtype("f32").itemsize == 80
    # vec4<f64> has size and alignment 32; a vec4<u32> behind it is padded up to the struct alignment
    assert fg.surface_dtype("f64").itemsize == 14 * 32 + 32
    assert fg.surface_dtype("f64").fields["ids1"][1] == 14 * 32 + 16
    assert fg.ray_dtype("f64").itemsize == 2 * 32 + 32
    assert fg.params_dtype("f64").itemsize == 64 + 2 * 32


def test_load_wgsl_swaps_only_the_alias():
    f32 = fg.load_wgsl("types", "sag", "intersect", "trace")
    f64 = fg.load_wgsl("types", "sag", "intersect", "trace", real="f64")
    assert "alias real = f32;" in f32
    assert "alias real = f64;" in f64
    assert f64.replace("alias real = f64;", "alias real = f32;") == f32
    with pytest.raises(ValueError, match="alias"):
        fg.load_wgsl("sag", real="f64")


def test_pack_rounds_the_origin_and_keeps_the_residual():
    b = fg.TableBuilder()
    b.mirror("M", (500.1234567, -499.7654321, 123.456789), (1.0, 2.0, 3.0), 5.0)
    arrays = b.build().arrays()
    row = fg.pack_surfaces(arrays)[0]
    hi = np.array([row["rot0"][3], row["rot1"][3], row["rot2"][3]], dtype=np.float64)
    assert np.all(hi != arrays["origin"][0])
    # the residual is in the local frame, applied after the rotation (see to_local)
    back = hi + arrays["rot"][0].T @ row["origin_lo"][:3].astype(np.float64)
    assert np.max(np.abs(back - arrays["origin"][0])) < 1e-11


def test_origin_residual_survives_the_shader_compiler(device):
    """Regression: the Intel driver reassociated (p - hi) - lo to p - (hi + lo), which rounded lo away (1e-5 mm).

    With the form in ``to_local`` the GPU's local coordinates must be good to well under one ulp of the 500 mm position;
    with the origin rounded to f32 in the table they must not be, or this test cannot see the defect.
    """
    source = (fg.SHADER_DIR / "probe.wgsl").read_text(encoding="utf-8")
    old = "sag_out[id.x] = SagSample(vec4r(v.z, gx, gy, local.z - v.z), vec4r(normal, flag));"
    assert old in source
    debug = source.replace(old, "sag_out[id.x] = SagSample(vec4r(local, v.z), vec4r(normal, flag));")
    b = fg.TableBuilder()
    b.zmx("L", "AX2510-A.zmx", (499.93, -499.87, 499.81), (1.0, 2.0, 3.0), wl_um=0.55)
    table = b.build()
    index = table.index("L:S2")
    row = table.rows[index]
    xy = fg.surface_points(row.extent, 5000, stratum="vertex", seed=2)
    z = fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1])[0]
    global_f32 = (row.origin + np.column_stack([xy, z]) @ row.rotation.T).astype(np.float32)
    exact = (global_f32.astype(np.float64) - row.origin) @ row.rotation
    rounded = table.arrays()
    rounded["origin"] = rounded["origin"].astype(np.float32).astype(np.float64)
    with common.gpu_exclusive():
        good = fg.SagProbe(device, table, sources={"probe": debug}).sag(index, global_f32).astype(np.float64)
        bad = fg.SagProbe(device, rounded, sources={"probe": debug}).sag(index, global_f32).astype(np.float64)
    assert np.max(np.abs(good[:, :3] - exact)) < 3e-7
    assert np.max(np.abs(bad[:, :3] - exact)) > 1e-6


def test_encode_never_reads_back():
    source = inspect.getsource(fg.FastTracer.encode) + inspect.getsource(fg.FastTracer.run)
    assert "read_buffer" not in source
    assert "map_" not in source


def test_on_submitted_work_done_is_still_broken_in_the_pinned_wgpu(device):
    """The docstring's warning, and plan 408's clock: when wgpu is upgraded this fails and the warning must go."""
    with common.gpu_exclusive(), pytest.raises(TypeError):
        device.queue.on_submitted_work_done_sync()


# ---- the CPU reference against the project's sequential tracer ------------------


@pytest.mark.parametrize(
    ("file_name", "radius"),
    [
        ("LA1131.zmx", 10.0),
        ("AL100200G.zmx", 40.0),
        ("AX2510-A.zmx", 10.0),
        ("45-940.zmx", 1.2),
        ("45-089.zmx", 1.0),
        ("22-155.zmx", 2.0),
        ("PS810-A.zmx", 10.0),
        ("mirror_fold.zmx", 10.0),
        ("MPD124-M01.zmx", 10.0),
        ("plate_coordbrk20.zmx", 1.0),
    ],
)
def test_cpu_reference_equals_the_sequential_tracer(file_name, radius):
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path(file_name), glass=glass).system
    wl = system.wavelengths_um[system.primary_wl_index]
    b = fg.TableBuilder(glass)
    b.zmx("L", file_name, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=wl, pilot_w_mm=radius)
    table = b.build()
    pos, direction = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 400, radius=radius, theta=1e-2, back_mm=30.0, seed=5)
    seq = trace(system, RayBundle(pos, direction, wl), glass, start_surface=1)
    assert seq.valid.mean() > 0.5
    cpu = fg.cpu_trace(table, pos, direction)
    assert cpu.counters["medium_mismatch"] == 0
    compared = 0
    for i, row in enumerate(table.rows):
        k = int(row.label.split(":S")[1])
        at_row = (cpu.code >> 2) == i
        roots, where = cpu.root[at_row], np.flatnonzero(at_row)
        ok = seq.valid[roots]
        roots, where = roots[ok], where[ok]
        assert roots.size > 0, row.label
        assert np.max(np.linalg.norm(cpu.pos[where] - seq.pos[k - seq.start_surface + 1, roots], axis=1)) <= 1e-9
        assert np.max(np.abs(cpu.opl[where] - seq.opl[k - seq.start_surface + 1, roots])) <= 1e-9
        assert np.max(np.linalg.norm(cpu.dir[where] - seq.dir[k - seq.start_surface + 1, roots], axis=1)) <= 1e-12
        compared += roots.size
    assert compared >= 200


def test_cpu_reference_sees_a_planted_change():
    """The comparison above must be able to fail: the same code with the lens index off."""
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path("LA1131.zmx"), glass=glass).system
    b = fg.TableBuilder(glass)
    b.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    table.rows[0] = replace(table.rows[0], n_plus=table.rows[0].n_plus * (1.0 + 1e-6))
    pos, direction = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100, radius=10.0, theta=1e-2, back_mm=30.0, seed=5)
    seq = trace(system, RayBundle(pos, direction, WL), glass, start_surface=1)
    cpu = fg.cpu_trace(table, pos, direction)
    at_s2 = (cpu.code >> 2) == 1
    assert np.max(np.abs(cpu.opl[at_s2] - seq.opl[2, cpu.root[at_s2]])) > 1e-9


# ---- the sign rule (preamble: any lane computing a phase) ----------------------


@pytest.mark.parametrize("direction_z", [1.0, -1.0])
def test_converging_lens_focuses_at_plus_f(device, direction_z):
    """f = 100 mm focuses at +100 mm along the propagation, on both tracers, and the element OPL has the D18 sign."""
    f = 100.0
    b = fg.TableBuilder()
    b.lens_ideal("L", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 20.0, f_mm=f)
    b.detector("D", (0.0, 0.0, direction_z * f), (0.0, 0.0, -direction_z), 20.0)
    table = b.build()
    h = np.array([0.0, 0.5, 2.0, 5.0])
    pos = np.column_stack([h, np.zeros(4), np.full(4, -direction_z * 50.0)])
    direction = np.tile((0.0, 0.0, direction_z), (4, 1))
    cpu = fg.cpu_trace(table, pos, direction)
    at_d = cpu.code >> 2 == 1
    order = np.argsort(cpu.root[at_d])
    assert np.max(np.abs(cpu.pos[at_d][order][:, :2])) < 1e-12
    # sqrt(f² + h²) - f - h²/(2f) = -h⁴/(8f³) + ...: a wrong sign would give +h²/f here
    expected = np.sqrt(f * f + h * h) - f - h * h / (2.0 * f)
    assert np.allclose(cpu.opl[at_d][order] - cpu.opl[at_d][order][0], expected, atol=1e-11)
    events, _, _ = gpu_trace(device, table, pos, direction)
    gpu_at_d = events["tag"][:, 2] >> 2 == 1
    gpu_order = np.argsort(events["tag"][gpu_at_d, 0])
    gpu = events[gpu_at_d][gpu_order]
    assert np.max(np.abs(gpu["pos_opl"][:, :2])) < 1e-4
    assert np.max(np.abs(gpu["pos_opl"][:, 3] - gpu["pos_opl"][0, 3] - expected)) < 2e-5


# ---- the WGSL sag --------------------------------------------------------------


@pytest.mark.parametrize(
    ("file_name", "surface", "kind"),
    [
        ("LA1131.zmx", "S1", "STANDARD"),
        ("AL100200G.zmx", "S1", "EVENASPH"),
        ("AX2510-A.zmx", "S2", "ODDASPHE"),
        ("45-940.zmx", "S1", "TOROIDAL"),
    ],
)
def test_lens_files_use_the_kind_the_plan_assumes_and_the_sag_agrees(device, file_name, surface, kind):
    b = fg.TableBuilder()
    b.zmx("L", file_name, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    index = table.index(f"L:{surface}")
    row = table.rows[index]
    assert row.surface.kind == kind
    # away from a hemisphere rim: at the rim this limit does not hold in f32, which E5 reports
    points = fg.surface_points(row.extent, 5000, seed=3)
    z, gx, gy = fg.cpu_sag(row.surface, points[:, 0], points[:, 1])
    keep = np.hypot(gx, gy) <= 5.0
    with common.gpu_exclusive():
        out = fg.SagProbe(device, table).sag(index, np.column_stack([points, z])[keep], local=True).astype(np.float64)
    assert np.all(out[:, 7] == 1.0)
    assert np.max(np.abs(out[:, 0] - z[keep])) <= 1e-4
    assert np.max(np.abs(out[:, 1] - gx[keep])) <= 1e-4
    assert np.max(np.abs(out[:, 2] - gy[keep])) <= 1e-4


def _coverage_surfaces():
    even = tuple(zip(range(1, 9), (1e-3, -1e-5, 2e-8, -3e-11, 4e-14, -5e-17, 6e-20, -7e-23), strict=True))
    odd = tuple(zip(range(1, 9), (0.05, 1e-3, -1e-4, 2e-6, -3e-8, 4e-10, -5e-12, 6e-14), strict=True))
    tor = ((1, 0.0), *zip(range(2, 9), (1e-3, -1e-5, 2e-8, -3e-11, 4e-14, -5e-17, 6e-20), strict=True))
    return {
        "hyperboloid": (make_surface(0, "STANDARD", curv=0.05, conic=-3.0), 20.0),
        "even all terms": (make_surface(0, "EVENASPH", curv=0.02, conic=-0.5, parm=even), 20.0),
        "odd all terms": (make_surface(0, "ODDASPHE", curv=0.01, parm=odd), 20.0),
        "cylinder polynomial": (make_surface(0, "TOROIDAL", curv=0.05, conic=-0.5, parm=tor), 15.0),
        "toroid R>0": (make_surface(0, "TOROIDAL", curv=0.05, parm=((1, 30.0),)), 10.0),
        "toroid R<0": (make_surface(0, "TOROIDAL", curv=-0.02, parm=((1, -40.0),)), 10.0),
    }


@pytest.mark.parametrize("name", list(_coverage_surfaces()))
def test_every_wgsl_term_matches_python(device, name):
    """The four lenses leave most PARM at zero; a wrong term there must not hide. Each term moves the result by far more
    than the limit, checked by zeroing each one in the next test."""
    surface, radius = _coverage_surfaces()[name]
    b = fg.TableBuilder()
    b.shape("S", surface, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (fg.EXT_CIRC, radius, radius, 0.0, 0.0))
    table = b.build()
    points = fg.surface_points(table.rows[0].extent, 5000, seed=4)
    z, gx, gy = fg.cpu_sag(surface, points[:, 0], points[:, 1])
    with common.gpu_exclusive():
        out = fg.SagProbe(device, table).sag(0, np.column_stack([points, z]), local=True).astype(np.float64)
    assert np.all(out[:, 7] == 1.0)
    assert np.max(np.abs(out[:, 0] - z)) <= 1e-4
    assert np.max(np.abs(out[:, 1] - gx)) <= 1e-4
    assert np.max(np.abs(out[:, 2] - gy)) <= 1e-4


@pytest.mark.parametrize("name", ["even all terms", "odd all terms", "cylinder polynomial"])
def test_every_polynomial_term_matters(name):
    """Zeroing any one PARM must move z by more than the limit, or the test above would not see a wrong term."""
    surface, radius = _coverage_surfaces()[name]
    points = fg.surface_points((fg.EXT_CIRC, radius, radius, 0.0, 0.0), 2000, seed=4)
    z0 = fg.cpu_sag(surface, points[:, 0], points[:, 1])[0]
    terms = [(i, v) for i, v in surface.parm if v != 0.0]
    assert len(terms) >= 7
    for i, _ in terms:
        cut = replace(surface, parm=tuple((j, 0.0 if j == i else v) for j, v in surface.parm))
        z1 = fg.cpu_sag(cut, points[:, 0], points[:, 1])[0]
        assert np.max(np.abs(z1 - z0)) > 1e-4, (name, i)


def test_outside_the_domain_is_flagged_not_nan(device):
    """No NaN reliance: beyond a hemisphere the probe reports a flag, the CPU a NaN. The rim itself has no gradient."""
    b = fg.TableBuilder()
    b.zmx("L", "45-940.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    index = table.index("L:S1")
    points = np.array([[0.0, 1.6, 0.0], [0.0, -1.7, 0.0], [0.0, 1.5, 0.0], [0.0, 1.0, 0.0]])
    with common.gpu_exclusive():
        out = fg.SagProbe(device, table).sag(index, points, local=True)
    assert out[:2, 7].tolist() == [0.0, 0.0]
    assert out[2, 7] > 0.0  # c² rounds up in f32: the rim itself must still be inside
    assert out[3, 7] == 1.0
    z = fg.cpu_sag(table.rows[index].surface, points[:, 0], points[:, 1])[0]
    assert np.isnan(z[:2]).all() and np.isfinite(z[2:]).all()
    assert out[2, 6] == pytest.approx(0.0, abs=2e-3)  # the rim's normal is in the plane
    assert abs(out[2, 5]) == pytest.approx(1.0, abs=2e-6)


def test_cone_apex_gradient_is_zero_exactly_there(device):
    b = fg.TableBuilder()
    b.zmx("L", "AX2510-A.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=0.55)
    table = b.build()
    index = table.index("L:S2")
    with common.gpu_exclusive():
        out = fg.SagProbe(device, table).sag(index, np.array([[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0]]), local=True)
    assert out[0, :3].tolist() == [0.0, 0.0, 0.0]  # geometry/sag/oddasphe.py defines it so
    assert out[1, 1] == pytest.approx(-0.1763269807085, rel=1e-6)


# ---- intersection --------------------------------------------------------------


def test_newton_stays_within_eight_and_finds_the_cpu_hit(device):
    b = fg.TableBuilder()
    for file_name in ("LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "45-940.zmx"):
        b.zmx(file_name, file_name, (500.0, -500.0, 500.0), (1.0, 2.0, 3.0), wl_um=WL)
    table = b.build()
    quads = table.arrays()["quad"]
    rng = np.random.default_rng(6)
    for index, row in enumerate(table.rows):
        if row.surface.kind == "STANDARD" and row.surface.curv == 0.0:
            continue
        n = 4000
        xy = fg.surface_points(row.extent, n, seed=6)
        z = fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1])[0]
        tilt, psi = rng.uniform(0.0, 0.5, n), rng.uniform(0.0, 2.0 * math.pi, n)
        d_l = np.column_stack([np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), np.cos(tilt)])
        p_l = np.column_stack([xy, z]) - 200.0 * d_l
        pos, direction = row.origin + p_l @ row.rotation.T, d_l @ row.rotation.T
        cpu = fg.cpu_first_forward(
            row.surface, quads[index], row.extent, p_l, d_l, np.full(n, -1e-7), np.zeros(n, dtype=bool)
        )
        with common.gpu_exclusive():
            out = fg.SagProbe(device, table).hit(index, pos.astype(np.float32), direction.astype(np.float32))
        got = out[:, 7] > 0.0
        assert np.count_nonzero(cpu["ok"] != got) <= 0.01 * n, row.label  # only at the rim, by rounding
        assert out[got, 9].max() <= fg.NEWTON_LIMIT
        both = got & cpu["ok"]
        assert both.sum() > 0.9 * n
        assert np.percentile(np.linalg.norm(out[both, :3].astype(float) - cpu["hit"][both], axis=1), 99) < 3e-4, (
            row.label
        )


def test_a_ray_leaving_a_surface_can_hit_it_again(device):
    """A concave mirror: repeated bounces on one surface need the second root, with the root just left dropped."""
    b = fg.TableBuilder()
    b.shape(
        "M",
        make_surface(0, "STANDARD", curv=0.1),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (fg.EXT_CIRC, 9.9, 9.9, 0.0, 0.0),
        interaction=fg.INT_MIRROR,
    )
    table = b.build()
    # just above the bowl, nearly tangent to it: a whispering-gallery path along the wall
    pos = np.array([[0.0, -3.0, 0.5], [1.0, -3.0, 0.56]])
    direction = np.array([[0.0, 1.0, -0.30], [0.1, 1.0, -0.29]])
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=8)
    assert np.count_nonzero(cpu.code == fg.surface_code(0, fg.V_REFLECT)) >= 6
    events, _, _ = gpu_trace(device, table, pos, direction, max_depth=8)
    result = fg.compare_events(events, cpu, WL)
    assert result["event_agreement"] == 1.0
    assert result["pos_max_mm"] < 1e-3


def test_second_root_when_the_first_is_outside_the_surface(device):
    """Two axial crossings of a shallow bowl's sphere, the first beyond its rim: the first valid root is the second."""
    b = fg.TableBuilder()
    b.shape(
        "M",
        make_surface(0, "STANDARD", curv=0.05),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (fg.EXT_CIRC, 5.0, 5.0, 0.0, 0.0),
        interaction=fg.INT_ABSORB,
    )
    table = b.build()
    # along +y at z = 0.1, through the sphere's lower cap (it crosses at y = ±sqrt(2 R z - z²) = ±1.41): from y = -8 two
    # forward roots, from y = -1 only the far one
    pos = np.array([[0.0, -8.0, 0.1], [0.0, -1.0, 0.1]])
    direction = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    cpu = fg.cpu_trace(table, pos, direction)
    events, _, _ = gpu_trace(device, table, pos, direction)
    assert fg.compare_events(events, cpu, WL)["event_agreement"] == 1.0
    assert np.count_nonzero(cpu.code == fg.surface_code(0, fg.V_ABSORB)) == 2


# ---- the branching tracer -------------------------------------------------------


def test_branching_tree_of_a_mach_zehnder(device):
    """1 root -> 2 at BS1 -> 2 mirrors -> 4 at BS2 -> 2 detectors each: exact counts on both tracers."""
    scene = bs.s_mz_l(1.0)
    table = fg.table_from_scene(scene)
    pos, direction = fg.source_rays(scene.source, 50, seed=7)
    cpu = fg.cpu_trace(table, pos, direction)
    events, counters, _ = gpu_trace(device, table, pos, direction)
    assert cpu.counters["absorbed"] == 4 * 50
    assert counters["absorbed"] == 4 * 50
    assert counters["max_generation"] == 4 * 50
    assert counters["rays_traced"] == cpu.counters["rays_traced"]
    assert counters["ray_overflow"] == 0
    result = fg.compare_events(events, cpu, scene.source.wl_um)
    assert result["event_agreement"] == 1.0
    assert result["terminal_agreement"] == 1.0
    assert result["nonzero_pos_fraction"] > 0.5


def test_signature_is_the_chain_of_event_codes(device):
    """A path's signature on either tracer is ``signature_of`` its codes, so a table gives the expected key."""
    b = fg.TableBuilder()
    b.splitter("S", (0.0, 0.0, 0.0), (0.0, 1.0, -1.0), 5.0, r=0.25)
    b.detector("T", (0.0, 0.0, 20.0), (0.0, 0.0, -1.0), 5.0)
    b.detector("R", (0.0, 20.0, 0.0), (0.0, -1.0, 0.0), 5.0)
    table = b.build()
    pos, direction = np.array([[0.0, 0.0, -10.0]]), np.array([[0.0, 0.0, 1.0]])
    transmitted = fg.signature_of([int(fg.surface_code(0, fg.V_THROUGH)), int(fg.surface_code(1, fg.V_ABSORB))])
    reflected = fg.signature_of([int(fg.surface_code(0, fg.V_REFLECT)), int(fg.surface_code(2, fg.V_ABSORB))])
    cpu = fg.cpu_trace(table, pos, direction)
    assert set(cpu.sig[cpu.code & 3 == fg.V_ABSORB].tolist()) == {transmitted, reflected}
    assert cpu.power[cpu.sig == transmitted][0] == pytest.approx(0.75)
    assert cpu.power[cpu.sig == reflected][0] == pytest.approx(0.25)
    events, _, _ = gpu_trace(device, table, pos, direction)
    stopped = events[(events["tag"][:, 2] & 3) == fg.V_ABSORB]
    assert set(stopped["tag"][:, 1].tolist()) == {transmitted, reflected}


def test_splitter_power_and_depth_limits(device):
    """Two mirrors facing a splitter in a cavity would never end: min_power and max_depth stop it, on both tracers."""
    b = fg.TableBuilder()
    b.mirror("A", (0.0, 0.0, 30.0), (0.0, 0.0, 1.0), 10.0)
    b.mirror("B", (0.0, 0.0, -30.0), (0.0, 0.0, 1.0), 10.0)
    b.splitter("S", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, r=0.5)
    table = b.build()
    pos = np.array([[0.0, 0.0, -10.0]])
    direction = np.array([[0.0, 0.0, 1.0]])
    for max_depth, min_power in ((8, 1e-6), (32, 1e-3)):
        cpu = fg.cpu_trace(table, pos, direction, max_depth=max_depth, min_power=min_power)
        events, counters, _ = gpu_trace(
            device,
            table,
            pos,
            direction,
            max_depth=max_depth,
            min_power=min_power,
            max_events=1 << 16,
            max_rays=1 << 14,
        )
        for key in ("low_power", "depth_limited", "rays_traced"):
            assert counters[key] == cpu.counters[key], (max_depth, key)
        assert fg.compare_events(events, cpu, WL)["event_agreement"] == 1.0
    assert cpu.counters["low_power"] > 0


def test_ray_capacity_is_counted_not_exceeded(device):
    scene = bs.s_mz_l(1.0)
    table = fg.table_from_scene(scene)
    pos, direction = fg.source_rays(scene.source, 100, seed=8)
    _, counters, _ = gpu_trace(device, table, pos, direction, max_rays=150, max_events=1 << 12)
    assert counters["ray_overflow"] > 0
    assert counters["max_generation"] <= 150


@pytest.mark.parametrize("stride", [3, 2])
def test_line_buffer_format(device, stride):
    """A, B, NaN for a line, A, B for segments; only displayed roots; every segment is a piece of its root's path."""
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(200, seed=9)
    events, counters, segments = gpu_trace(
        device, table, pos, direction, n_display=40, segment_stride=stride, max_segments=4000, max_depth=16
    )
    assert segments.shape == (4000, stride, 3)
    used = np.isfinite(segments[:, 0, 0])
    assert used.sum() == counters["seg_count"] > 40
    assert used[: counters["seg_count"]].all()  # no gap inside the used range, NaN after it
    assert np.isnan(segments[~used]).all()
    assert np.isfinite(segments[used, :2]).all()
    if stride == 3:
        assert np.isnan(segments[:, 2]).all()
    # the ends of the displayed segments are event positions of displayed roots, and only of those
    shown = events[events["tag"][:, 0] < 40]
    other = events[events["tag"][:, 0] >= 40]
    points = {tuple(row) for row in shown["pos_opl"][:, :3].tolist()}
    ends = [tuple(row) for row in segments[used, 1].astype(np.float32).tolist()]
    assert sum(end in points for end in ends) >= 0.95 * len(ends)
    other_points = {tuple(row) for row in other["pos_opl"][:, :3].tolist()}
    assert sum(end in other_points for end in ends) < 0.05 * len(ends)


def test_a_smaller_frame_leaves_no_stale_segment(device):
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(100, seed=10)
    with common.gpu_exclusive():
        tracer = fg.FastTracer(device, max_rays=1024, max_segments=4000, max_depth=16)
        tracer.set_table(table)
        tracer.set_rays(pos, direction, n_display=100)
        tracer.run()
        big = np.isfinite(tracer.read_segments()[:, 0, 0]).sum()
        tracer.set_rays(pos[:10], direction[:10], n_display=10)
        tracer.run()
        small = np.isfinite(tracer.read_segments()[:, 0, 0]).sum()
    assert small == tracer.read_counters()["seg_count"]
    assert 0 < small < big


def test_segment_capacity_is_counted_not_exceeded(device):
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(100, seed=11)
    _, counters, segments = gpu_trace(device, table, pos, direction, n_display=100, max_segments=50, max_depth=16)
    assert counters["seg_count"] > 50
    assert segments.shape[0] == 50
    assert np.isfinite(segments[:, :2]).all()


def test_a_drag_only_rewrites_the_table(device):
    """``move_part`` on the arrays is the same table as a rebuild, and the tracer follows it with no new buffers."""
    b = fg.TableBuilder()
    b.mirror("M", (0.0, 0.0, 50.0), (0.0, 1.0, -1.0), 10.0)
    b.detector("D", (0.0, 80.0, 50.0), (0.0, -1.0, 0.0), 20.0)
    table = b.build()
    arrays = table.arrays()
    delta = (1.5, 0.0, -0.25)
    fg.move_part(arrays, 0, delta)
    rebuilt = fg.TableBuilder()
    rebuilt.mirror("M", (1.5, 0.0, 49.75), (0.0, 1.0, -1.0), 10.0)
    rebuilt.detector("D", (0.0, 80.0, 50.0), (0.0, -1.0, 0.0), 20.0)
    for key, value in rebuilt.build().arrays().items():
        assert np.allclose(arrays[key], value, atol=1e-12), key
    pos = np.array([[1.5, 0.0, 0.0]])
    direction = np.array([[0.0, 0.0, 1.0]])
    with common.gpu_exclusive():
        tracer = fg.FastTracer(device, max_rays=16, max_segments=16, max_events=64, max_depth=8)
        tracer.set_rays(pos, direction)
        tracer.set_table(table)
        tracer.run()
        before = tracer.read_events()
        tracer.set_table(arrays)
        tracer.run()
        after = tracer.read_events()
    assert before["tag"][0, 2] == after["tag"][0, 2]
    assert after["pos_opl"][0, 2] == pytest.approx(49.75, abs=1e-4)
    assert before["pos_opl"][0, 2] == pytest.approx(50.0, abs=1e-4)


def test_pygfx_draws_the_line_buffer():
    """The docstring's recipe: pygfx reads the tracer's buffer directly, NaN gaps included, with no readback."""
    import pygfx as gfx
    import wgpu
    from rendercanvas.offscreen import RenderCanvas

    table = fg.demo_scene()
    pos, direction = fg.demo_rays(100, seed=14)
    with common.gpu_exclusive():
        canvas = RenderCanvas(size=(400, 240))
        renderer = gfx.renderers.WgpuRenderer(canvas)
        shared = gfx.renderers.wgpu.get_shared().device
        tracer = fg.FastTracer(shared, max_rays=4096, max_segments=4000, max_depth=16)
        tracer.set_table(table)
        tracer.set_rays(pos, direction, n_display=100)
        buffer = gfx.Buffer(nbytes=tracer.segment_bytes, nitems=tracer.segment_vertices, format="3xf4")
        buffer._wgpu_object = tracer.segment_buffer
        buffer._wgpu_usage = int(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC)
        scene = gfx.Scene()
        scene.add(gfx.Background.from_color("#000"))
        scene.add(gfx.Line(gfx.Geometry(positions=buffer), gfx.LineMaterial(thickness=1.0, color="#fff")))
        camera = gfx.OrthographicCamera(900, 500)
        camera.local.position = (300, 100, 500)
        camera.look_at((300, 100, 0))

        def frame():
            encoder = shared.create_command_encoder()
            tracer.encode(encoder)
            shared.queue.submit([encoder.finish()])
            renderer.render(scene, camera)

        canvas.request_draw(frame)
        lit = np.count_nonzero(np.asarray(canvas.draw())[..., :3].sum(axis=2))
        tracer.set_rays(pos, direction, n_display=0)
        dark = np.count_nonzero(np.asarray(canvas.draw())[..., :3].sum(axis=2))
    assert lit > 500  # a path through the scene
    assert dark == 0  # nothing displayed: every cell is NaN, and a NaN draws nothing


def test_rim_and_medium_counters_fire(device):
    """Plan 163's positive cases, on both tracers."""
    b = fg.TableBuilder()
    b.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    section = table.rows[0].sec_plus
    n_glass = table.rows[0].n_plus
    cases = {
        # in glass, sideways: S1 is reached only past its 12.7 mm rim, S2 never: rim_absorbed
        "rim_absorbed": (((0.0, 0.0, 4.0), (0.0, 1.0, 0.0)), section, n_glass),
        # in air inside the glass region, toward S1 from its glass side: medium_mismatch
        "medium_mismatch": (((0.0, 0.0, 2.0), (0.0, 0.0, -1.0)), fg.AIR, 1.0),
        # in glass at 60° onto the flat S2: total internal reflection
        "tir": (((0.0, 0.0, 4.0), (0.0, math.sin(math.radians(60.0)), math.cos(math.radians(60.0)))), section, n_glass),
    }
    for name, ((start, way), sec, n0) in cases.items():
        pos, direction = np.array([start]), np.array([way])
        cpu = fg.cpu_trace(table, pos, direction, n0=n0, section0=sec)
        events, counters, _ = gpu_trace(device, table, pos, direction, n0=n0, section0=sec)
        assert cpu.counters[name] >= 1, name
        assert counters[name] == cpu.counters[name], name
        assert fg.compare_events(events, cpu, WL)["event_agreement"] == 1.0, name


def test_aperture_blocks_only_inside_the_part(device):
    """landscape.zmx: air-air stop of radius 3 in a part of radius 12.7 (plan 159)."""
    b = fg.TableBuilder()
    b.zmx("L", "landscape.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    assert table.rows[0].aperture is not None
    assert table.rows[0].extent[1] == 12.7
    pos = np.array([[1.0, 0.0, -10.0], [5.0, 0.0, -10.0], [20.0, 0.0, -10.0]])
    direction = np.tile((0.0, 0.0, 1.0), (3, 1))
    cpu = fg.cpu_trace(table, pos, direction)
    events, counters, _ = gpu_trace(device, table, pos, direction)
    assert counters["vignetted"] == cpu.counters["vignetted"] == 1
    blocked = events[(events["tag"][:, 2] & 3) == fg.V_ABSORB]
    assert blocked["tag"][0, 0] == 1
    assert fg.compare_events(events, cpu, WL)["event_agreement"] == 1.0


def test_extents_ignore_auto_diam(device):
    """22-155: S2 has an auto DIAM and no aperture; it takes S1's 2.7 mm through the glass section (plan 158, F35)."""
    b = fg.TableBuilder()
    b.zmx("L", "22-155.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL)
    table = b.build()
    assert table.rows[1].surface.semi_diameter_auto
    assert table.rows[1].extent[1] == 2.7


def test_gpu_f64_path_runs_when_the_adapter_has_it(device):
    """The E9 lane's starting point: same tracer through the alias, f64 tolerances, ≤ 1e-9 mm from CPU f64."""
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(500, seed=12)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=16)
    with common.gpu_exclusive():
        f64_ok = "shader-f64" in device.adapter.features
        if not f64_ok:
            with pytest.raises(Exception):  # noqa: B017, PT011 - a device without the feature refuses the shader
                fg.FastTracer(device, real="f64")
            return
        device64 = fg.acquire_device(required_features=["shader-f64"])
        tracer = fg.FastTracer(device64, real="f64", max_rays=8192, max_segments=64, max_events=1 << 16, max_depth=16)
        tracer.set_table(table)
        tracer.set_rays(pos, direction)
        tracer.run()
        events = tracer.read_events()
    result = fg.compare_events(events, cpu, WL)
    assert result["terminal_agreement"] == 1.0
    assert result["pos_max_mm"] <= 1e-9


def test_software_adapter_is_functional(device):
    """Plan 381: function only on the fallback adapter, no time limit. No adapter at all would raise, never skip."""
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(200, seed=13)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=16)
    with common.gpu_exclusive():
        software = fg.acquire_device(software=True)
        assert software.adapter.info["adapter_type"] == "CPU"
    events, _, _ = gpu_trace(software, table, pos, direction, max_depth=16)
    result = fg.compare_events(events, cpu, WL)
    assert result["terminal_agreement"] >= 0.999
    assert result["pos_max_mm"] < 0.1


# ---- the reference file ---------------------------------------------------------


def test_reference_file_is_fresh():
    """Every stored output recomputed from the stored inputs, bit for bit."""
    assert make_ref.check() == []


def test_reference_check_catches_a_change(tmp_path):
    """Negative control: one changed value and one changed input must be reported."""
    planted = tmp_path / "gpu_reference.npz"
    ref = make_ref.load_reference()
    ref["sag/STANDARD/zg"] = ref["sag/STANDARD/zg"].copy()
    ref["sag/STANDARD/zg"][5, 0] += 1e-12
    label = make_ref.meta_of(ref)["scenes"][0]
    ref[f"trace/{label}/opl"] = ref[f"trace/{label}/opl"].copy()
    ref[f"trace/{label}/opl"][0] += 1e-9
    np.savez(planted, **ref)
    problems = make_ref.check(planted)
    assert "sag/STANDARD/zg" in problems
    assert f"trace/{label}/opl" in problems
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_reference_file_reproduces_e5_on_this_gpu(device):
    """What ``verify_gpu.py`` will do on another PC, from the file alone: sag at every placement, then every scene."""
    ref = make_ref.load_reference()
    meta = make_ref.meta_of(ref)
    assert meta["n_sag"] == 100_000
    assert set(meta["sag_cases"]) == {"STANDARD", "EVENASPH", "ODDASPHE", "TOROIDAL"}
    placements = list(meta["placements"])
    assert {"xyz +500", "xyz -500", "+500 tilted", "-500 tilted"} <= set(placements)
    for place in placements:
        arrays = make_ref.table_arrays(ref, f"table/{place}")
        labels = ref[f"table/{place}/labels"].tolist()
        with common.gpu_exclusive():
            probe = fg.SagProbe(device, arrays)
            for kind, (file_name, surface) in meta["sag_cases"].items():
                index = labels.index(f"{file_name}:{surface}")
                xy = ref[f"sag/{kind}/xy"].astype(np.float64)
                zg = ref[f"sag/{kind}/zg"]
                local = np.column_stack([xy, zg[:, 0]])
                glob = (arrays["origin"][index] + local @ arrays["rot"][index]).astype(np.float32)
                out = probe.sag(index, glob).astype(np.float64)
                keep = np.hypot(zg[:, 1], zg[:, 2]) <= 3.0  # below this z holds end to end, E5 reports the rest
                assert np.max(np.abs(out[keep, 0] - zg[keep, 0])) <= 1e-4, (place, kind)
    for label in meta["scenes"]:
        prefix = f"trace/{label}"
        events, counters, _ = gpu_trace(
            device,
            make_ref.table_arrays(ref, f"{prefix}/table"),
            ref[f"{prefix}/pos0"],
            ref[f"{prefix}/dir0"],
            max_events=1 << 17,
        )
        assert counters["ray_overflow"] == 0
        result = fg.compare_events(events, make_ref.cpu_events(ref, label), float(ref[f"{prefix}/wl_um"]))
        assert result["terminal_agreement"] >= 0.999, label
        assert result["pos_max_mm"] < 5e-3, label


def test_e5_script_docstring_names_the_rerun():
    text = (common.BENCH_P0 / "e5_sag.py").read_text(encoding="utf-8")
    assert "uv run python scripts/bench_p0/e5_sag.py" in text
    assert "plan row 409" in text
    assert Path(common.REPO / "scripts" / "make_gpu_reference.py").exists()
