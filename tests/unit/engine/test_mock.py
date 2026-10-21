"""MockSession: protocol conformance, determinism, shapes, progressive jobs, cancel, timing."""

from __future__ import annotations

import inspect
import math
import threading
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import (
    HEARTBEAT_S,
    CacheStatus,
    ProgressUpdate,
    SessionProtocol,
)
from optray.contracts.source_imaging_types import LaserSource, Mask
from optray.contracts.wave_types import GridSpec
from optray.engine.mock import F_MM, MockSession


@pytest.fixture
def sess():
    s = MockSession(step_s=0.0)
    yield s
    s.close()


def _collect(start, *args, timeout=5.0, **kw):
    ups: list[ProgressUpdate] = []
    done = threading.Event()

    def cb(u: ProgressUpdate) -> None:
        ups.append(u)
        if u.done:
            done.set()

    gen = start(*args, cb, **kw)
    assert done.wait(timeout)
    return gen, ups


def _mask() -> Mask:
    t = np.zeros((64, 64))
    t[24:40, 24:40] = 1.0
    return Mask(t=t, dx_mm=0.01, dy_mm=0.01, name="sq")


def test_protocol_conformance(sess):
    assert isinstance(sess, SessionProtocol)
    for name, member in vars(SessionProtocol).items():
        if name.startswith("_") or not callable(member):
            continue
        want = inspect.signature(member)
        got = inspect.signature(getattr(MockSession, name))
        assert list(got.parameters) == list(want.parameters), name
        for p, q in zip(got.parameters.values(), want.parameters.values(), strict=True):
            assert p.kind == q.kind and (p.default == q.default), (name, p.name)


def test_section_shapes_dtypes_and_determinism(sess):
    sess.set_grid(GridSpec(n=128))
    a, b = sess.section_at(30.0), sess.section_at(30.0)
    assert a.wave.shape == a.ideal.shape == a.medium_mask.shape == (128, 128)
    assert (
        a.wave.dtype == a.ideal.dtype == np.float64 and a.medium_mask.dtype == np.bool_
    )
    assert np.array_equal(a.wave, b.wave) and np.array_equal(a.ideal, b.ideal)
    assert not np.array_equal(a.wave, a.ideal)  # aberration ring distinguishes them
    assert a.generation == sess.generation and a.dx_mm > 0 and a.dy_mm > 0


def test_section_physics_focus_and_waist(sess):
    s_lo, s_hi = sess.s_range()
    far = sess.section_at(s_lo)
    assert far.radius_ideal_mm[0] == pytest.approx(
        1.0, rel=1e-3
    )  # waist at the object plane
    foc = (
        2.5 + F_MM
    )  # near-collimated beam focuses one f behind the thin lens (s = 2.5)
    w_focus = sess.section_at(foc).radius_ideal_mm[0]
    assert w_focus == pytest.approx(0.6328e-3 * F_MM / (math.pi * 1.0), rel=0.05)
    assert s_lo < foc < s_hi
    assert sess.paraxial().image_s_mm > 0


def test_section_follows_source(sess):
    g0 = sess.generation
    g1 = sess.set_source(LaserSource(0.5, (0.5, 2.0), -100.0, (1.0, 1.0)))
    assert g1 > g0
    r = sess.section_at(-100.0).radius_ideal_mm
    assert r[0] == pytest.approx(0.5, rel=1e-3) and r[1] == pytest.approx(2.0, rel=1e-3)


def test_side_view(sess):
    sv = sess.side_view()
    assert (
        sv.ray_paths.shape == (11, 4, 3)
        and sv.ray_valid.shape == (11,)
        and sv.ray_valid.all()
    )
    assert np.isfinite(sv.ray_paths).all()
    assert len(sv.outlines) == 3 and len(sv.vertex_frames) == len(sv.vertex_s_mm) == 4
    assert all(o.points.ndim == 2 and o.points.shape[1] == 3 for o in sv.outlines)
    assert sess.side_view(1).ray_paths.shape == (1, 4, 3)
    s, wx, wy = sess.beam_envelope(50)
    assert s.shape == wx.shape == wy.shape == (50,)
    with pytest.raises(ValueError):
        sess.side_view(0)


def test_lens_data_and_paraxial(sess):
    ld = sess.lens_data()
    assert [r.index for r in ld.rows] == [0, 1, 2, 3]
    assert ld.rows[1].glass == "N-BK7" and ld.rows[1].is_stop
    assert ld.paraxial.cardinal_y.efl_mm == pytest.approx(F_MM, rel=1e-9)
    assert all(m.shape == (2, 2) for _, m in ld.element_matrices_e1)
    sess.set_object_distance(200.0)
    p = sess.paraxial()
    assert p.object_distance_mm == 200.0 and p.magnification < 0  # real inverted image
    sess.set_object_distance(math.inf)
    assert sess.paraxial().magnification == 0.0


def test_open_lens_and_defaults(sess, tmp_path):
    p = tmp_path / "한글 렌즈.zmx"
    g = sess.generation
    res = sess.open_lens(p)
    assert res.ok and res.system is sess.system and res.system.source_path == p
    assert sess.generation > g
    d = sess.zmx_defaults()
    assert (
        d is not None
        and d.wl_um == pytest.approx(0.6328)
        and d.beam_diameter_mm == 10.0
    )
    assert (
        isinstance(sess.cache_status(), CacheStatus)
        and sess.cache_status().state == "ready"
    )
    sess.set_system(res.system)
    assert sess.system is res.system


def test_generation_monotonic(sess):
    gens = [
        sess.set_grid(GridSpec(n=64)),
        sess.set_surface_model("hybrid"),
        sess.set_object_distance(50.0),
        sess.set_source(LaserSource(0.6, (1.0, 1.0), -100.0, (1.0, 1.0))),
    ]
    assert gens == sorted(gens) and len(set(gens)) == 4 and sess.generation == gens[-1]


def test_rebuild_cache_callbacks():
    s = MockSession(step_s=0.0)
    seen: list[CacheStatus] = []
    done = threading.Event()

    def cb(st: CacheStatus) -> None:
        seen.append(st)
        if st.state == "ready":
            done.set()

    gen = s.rebuild_cache(cb)
    assert done.wait(2.0)
    assert [x.state for x in seen] == [
        "building_preview",
        "preview_ready",
        "building_full",
        "ready",
    ]
    assert all(x.generation == gen for x in seen) and s.cache_status().state == "ready"
    s.close()


def test_rebuild_cache_cancelled_by_setter():
    s = MockSession(step_s=0.3)
    seen: list[CacheStatus] = []
    s.rebuild_cache(seen.append)
    time.sleep(0.05)
    s.set_grid(GridSpec(n=64))
    t0 = time.perf_counter()
    while (
        not any(x.state == "cancelled" for x in seen) and time.perf_counter() - t0 < 1.0
    ):
        time.sleep(0.01)
    assert any(x.state == "cancelled" for x in seen)
    assert s.cache_status().state == "ready"  # the newer generation owns the status
    s.close()


def test_led_progressive(sess):
    gen, ups = _collect(sess.start_led_section, 10.0)
    imgs = [u for u in ups if u.image is not None]
    assert len(imgs) == 10 and ups[-1].done and not ups[-1].cancelled
    assert all(u.generation == gen and u.kind == "led" for u in ups)
    prog = [u.progress for u in ups]
    assert prog == sorted(prog) and prog[-1] == 1.0
    assert imgs[0].is_preview and imgs[0].image.shape == (256, 256)
    assert not imgs[-1].is_preview and imgs[-1].image.shape == (512, 512)
    assert imgs[0].dx_mm > imgs[-1].dx_mm > 0 and imgs[-1].image.dtype == np.float64


def test_mask_progressive_sharpens(sess):
    _, ups = _collect(sess.start_mask_imaging, _mask(), 5.0, n_points=500)
    imgs = [u for u in ups if u.image is not None]
    assert (
        len(imgs) == 10
        and ups[-1].done
        and ups[-1].n_total == 500
        and ups[-1].n_done == 500
    )
    assert imgs[0].is_preview and not imgs[-1].is_preview
    ref = np.abs(_mask().t) ** 2
    err = [float(np.abs(u.image - ref).mean()) for u in imgs]
    assert err[-1] < err[0]


def test_progressive_deterministic():
    runs = []
    for _ in range(2):
        s = MockSession(step_s=0.0)
        _, ups = _collect(s.start_mask_imaging, _mask(), 5.0)
        runs.append([u.image for u in ups if u.image is not None])
        s.close()
    assert all(np.array_equal(a, b) for a, b in zip(*runs, strict=True))


def test_heartbeat_gap_and_cancel_deadline():
    s = MockSession(step_s=0.5)
    ups: list[tuple[float, ProgressUpdate]] = []
    s.start_mask_imaging(_mask(), 5.0, lambda u: ups.append((time.perf_counter(), u)))
    time.sleep(0.4)
    t_cancel = time.perf_counter()
    s.cancel()
    deadline = t_cancel + 1.0
    while not any(u.done for _, u in ups) and time.perf_counter() < deadline:
        time.sleep(0.005)
    final = ups[-1][1]
    assert final.done and final.cancelled and ups[-1][0] - t_cancel < 1.0
    assert any(u.image is None for _, u in ups)  # heartbeats present
    gaps = [b[0] - a[0] for a, b in pairwise(ups) if not b[1].cancelled]
    assert (
        max(gaps) <= 5 * HEARTBEAT_S
    )  # scheduler jitter allowance; nominal pace is HEARTBEAT_S / 2
    s.close()


def test_newer_job_cancels_older():
    s = MockSession(step_s=0.5)
    first: list[ProgressUpdate] = []
    s.start_led_section(1.0, first.append)
    time.sleep(0.1)
    s.start_led_section(2.0, lambda u: None)
    t0 = time.perf_counter()
    while not (first and first[-1].done) and time.perf_counter() - t0 < 1.0:
        time.sleep(0.005)
    assert first[-1].done and first[-1].cancelled
    s.close()


def test_callback_exception_stops_task_quietly(sess):
    def bad(u):
        raise RuntimeError("boom")

    sess.start_led_section(1.0, bad)
    time.sleep(
        0.1
    )  # worker must not crash the process; nothing to assert beyond survival
    assert sess.generation >= 1


def test_section_under_20ms_at_256():
    s = MockSession()
    s.set_grid(GridSpec(n=256))
    s.section_at(10.0)  # warm up
    times = []
    for i in range(20):
        t0 = time.perf_counter()
        s.section_at(float(i * 5))
        times.append(time.perf_counter() - t0)
    assert float(np.median(times)) < 0.020, times
    s.close()


def test_thread_safe_section_calls(sess):
    sess.set_grid(GridSpec(n=64))
    errs: list[Exception] = []

    def work():
        try:
            for i in range(30):
                sess.section_at(float(i))
                sess.side_view()
                sess.set_object_distance(100.0 + i)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert not errs


def test_open_lens_accepts_str_path(sess):
    assert sess.open_lens(Path("x/y.zmx")).ok
