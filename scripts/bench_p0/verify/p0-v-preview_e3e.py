# ruff: noqa: E501
"""p0-v-preview E3 checks E: T0's silent fit failure, T1 fallbacks, small beams on a large detector, the clock.

- ``fit24``: S-L at w0 = 2.2-2.5: T0 (fit residual over FIT_RMS_WAVES, no badge), T1, own rays.
- ``focus``: T1 at a real lens's focus against S-L in one process, so the load cancels in the ratio.
- ``coarse``: T0's amplitude comes from 129 nodes: a small beam on a large detector against exact Gaussian.
- ``sml``: S-ML by an own double-pass ray trace.
- ``bare``: a bare LED (no collimator) on a Michelson against own spherical waves, OPD 0 to 20 mm.
- ``tilt``: an extended emitter with a tilted mirror (the shear comes from the tilt) against own plane waves.
- ``official``: the official branch of ``common`` without setting OPTRAY_BENCH_OFFICIAL: ``_held.perf`` set by hand, no
  lock taken, then what limits apply, what ``fft_threads`` the arms see, how many threads did FFT work, BLAS threads.
- ``cold``: ``rec.sample`` really starts empty? Which caches survive it? A planted delay through ``run_timing``.
- ``fresh``: the first preview of a fresh process against the later ones.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e3e.py --short <name>
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

import common  # noqa: E402
import e3_preview as e3  # noqa: E402
import numpy as np  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto.scene_path import resolved  # noqa: E402

from optray.wave import fft as wfft  # noqa: E402
from tests.data.bench_scenes import s_l, s_mich_l, s_ml, s_t  # noqa: E402

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = _load("v_ref", "p0-v-preview_ref.py")
eb = _load("v_e3b", "p0-v-preview_e3b.py")
ec = _load("v_e3c", "p0-v-preview_e3c.py")


def s_l_w(w):
    base = s_l()
    half = max(3.0, 3.5 * w)
    return resolved(
        replace(
            base,
            source=replace(base.source, w_mm=w),
            detectors=tuple(replace(d, half_width_mm=half, n_px=256) for d in base.detectors),
            parts=tuple(replace(q, radius_mm=25.0) if q.id in ("BS1", "BS2", "M_A", "M_B") else q for q in base.parts),
        )
    )


def run_fit24():
    rows = []
    for w in (2.2, 2.3, 2.4, 2.5):
        scene = s_l_w(w)
        row = {"w0": w, "V_own_rays": round(eb.own_v_sl(w), 4)}
        t0 = e3.preview_t0(scene)
        if isinstance(t0, e3.Refused):
            row["T0"] = f"refused {t0.code}: {t0.reason}"[:90]
        else:
            ia, ib = t0.arm_intensity
            row.update(
                V_T0=round(mt.v_mutual(t0.mutual, ia, ib), 4),
                fit_rms=round(t0.fit_rms_waves, 4),
                badges_T0=list(t0.badges),
                degree=t0.degree,
            )
        t1 = e3.preview_t1(scene)
        row["V_T1"] = round(mt.v_mutual(t1.mutual, *t1.arm_intensity), 4)
        row["warn_T1"] = list(t1.warnings)
        rows.append(row)
    return rows


def run_focus():
    rows = []
    scenes = [
        ("S-L plan scene", resolved(s_l())),
        ("LA1131 focus on D (w0 = 1)", resolved(ec.focus_scene(0.0, 0.3)[0])),
        ("S-LI (ideal lens)", resolved(ec.s_li())),
    ]
    for label, scene in scenes:
        wfft.clear_caches()
        cal = e3.calibration_ms()
        samples = []
        for _ in range(3):
            wfft.clear_caches()
            start = time.perf_counter()
            p = e3.preview_t1(scene)
            samples.append(1e3 * (time.perf_counter() - start))
        rows.append(
            {
                "case": label,
                "T1_ms_one_thread": [round(s) for s in samples],
                "calibration_ms": round(cal, 1),
                "T0": getattr(e3.preview_t0(scene), "code", "answers"),
                "splits_ms": {k: round(v) for k, v in p.splits_ms.items()},
                "field_n": p.field_n,
            }
        )
    return rows


def run_coarse():
    rows = []
    for w0, half, n_px in (
        (2.0, 6.0, 512),
        (1.0, 6.0, 512),
        (0.7, 12.0, 512),
        (0.7, 24.0, 512),
        (1.0, 24.0, 256),
        (0.6, 24.0, 256),
        (2.0, 24.0, 256),
    ):
        base = s_mich_l(1.0)
        scene = resolved(
            replace(
                base,
                source=replace(base.source, w_mm=w0),
                detectors=(replace(base.detector, half_width_mm=half, n_px=n_px),),
            )
        )
        det = e3.scene_detector(scene)
        xs, ys = det.axes_xy()
        xx, yy = np.meshgrid(xs, ys)
        wz = w0 * math.sqrt(1.0 + (300.0 * 0.6328e-3 / (math.pi * w0 * w0)) ** 2)
        exact = np.exp(-2.0 * (xx**2 + yy**2) / wz**2)
        row = {
            "w0": w0,
            "half": half,
            "n_px": n_px,
            "node_um": round(2 * half / 128 * 1e3),
            "w_over_node": round(w0 / (2 * half / 128), 2),
        }
        for tier, fn in e3.TIERS:
            p = fn(scene)
            m = p.arm_intensity[1]
            row[f"relL2_{tier}"] = round(
                float(np.linalg.norm(m / m.sum() - exact / exact.sum()) / np.linalg.norm(exact / exact.sum())), 4
            )
            row[f"badges_{tier}"] = list(p.badges)
        rows.append(row)
    return rows


def own_v_sml(w=1.0, lam=ref.LAM_R, m1_bfl=None):
    """Double pass through LA1131, convex first, mirror at the BFL; rays only. Arm B a plane wave of the same length."""
    n = float(ref.nbk7(np.array(lam)))
    r = eb.R_MM
    tc = eb.TC_MM
    efl = r / (n - 1.0)
    bfl = efl - tc / n
    z_mirror = tc + bfl if m1_bfl is None else tc + m1_bfl
    rho = np.linspace(1e-6, min(3.5 * w, 12.7), 20001)
    y = rho.copy()
    z = np.full_like(y, -1.0)
    dy, dz = np.zeros_like(y), np.ones_like(y)
    opl = np.zeros_like(y)
    y, z, dy, dz, opl = eb._sphere(y, z, dy, dz, r, r, 1.0, n, opl, -1)
    y, z, dy, dz, opl = eb._flat(y, z, dy, dz, tc, n, 1.0, opl)
    t = (z_mirror - z) / dz
    y, z, opl = y + t * dy, z + t * dz, opl + t
    # reflect: dz -> -dz
    dz = -dz
    t = (tc - z) / dz
    y, z, opl = y + t * dy, z + t * dz, opl + t
    # flat from the air side going -z
    s = dy / n
    dy, dz = s, -np.sqrt(1.0 - s * s)
    oz = z - r
    b = y * dy + oz * dz
    c = y * y + oz * oz - r * r
    t = -b + np.sqrt(b * b - c)  # going -z from inside the sphere, the forward root
    y2 = y + t * dy
    z2 = z + t * dz
    opl = opl + n * t
    nx, nz = y2 / r, (z2 - r) / r
    cos_i = dy * nx + dz * nz
    sign = np.where(cos_i < 0, -1.0, 1.0)
    nx, nz, cos_i = nx * sign, nz * sign, cos_i * sign
    mu = n
    root = np.sqrt(1.0 - mu * mu * (1.0 - cos_i * cos_i))
    dy2 = mu * dy + (root - mu * cos_i) * nx
    dz2 = mu * dz + (root - mu * cos_i) * nz
    # to a plane back in front of the lens, the same 200 mm the air arm has to the detector
    t = (-100.0 - z2) / dz2
    y3 = y2 + t * dy2
    opl3 = opl + t
    p = np.abs(y3)
    order = np.argsort(p)
    w_map = opl3 - opl3[0]
    i0 = np.exp(-2.0 * rho**2 / w**2)
    jac = np.abs(np.gradient(p, rho))
    i_a = i0 * rho / np.maximum(p * jac, 1e-30)
    i_b = np.exp(-2.0 * p**2 / w**2)
    power = np.trapezoid(i0 * rho, rho)
    del order
    return float(abs(np.trapezoid(np.sqrt(i_a * i_b) * np.exp(-2j * np.pi / lam * w_map) * p * jac, rho)) / power), bfl


def run_sml():
    v, bfl = own_v_sml()
    planted, _ = own_v_sml(m1_bfl=bfl + 1.0)
    scene = resolved(s_ml())
    row = {
        "V_own_rays": round(v, 4),
        "own_BFL_mm": round(bfl, 3),
        "plan_BFL_mm": 46.467,
        "pinned_v_ray": 0.9988,
        "planted_M1_1mm_off": round(planted, 4),
        "tripped": planted < v - 0.02,
    }
    for tier, fn in e3.TIERS:
        p = fn(scene)
        row[f"V_{tier}"] = round(mt.v_mutual(p.mutual, *p.arm_intensity), 4)
    return row


# --- bare LED on a Michelson: exact spherical waves ------------------------------------------------------------------------
def bare_scene(offset_mm, a=(1.0, 1.0), half=24.0, n_px=256, theta=0.02):
    base = s_t(0.0, 0.0)
    parts = tuple(q for q in base.parts if q.id != "COL")
    parts = tuple(
        replace(q, position=(0.0, 100.0 + offset_mm, 0.0), radius_mm=60.0)
        if q.id == "M1"
        else (replace(q, radius_mm=60.0) if q.id in ("M2", "BS") else q)
        for q in parts
    )
    arms = tuple(replace(arm, path=tuple(t for t in arm.path if t != "COL:P")) for arm in base.arms)
    src = replace(base.source, fwhm_um=0.0, emitter_mm=a, theta_rad=theta, w_mm=theta * 350.0)
    return replace(
        base, parts=parts, arms=arms, source=src, detectors=(replace(base.detector, half_width_mm=half, n_px=n_px),)
    )


def bare_truth(pts, offset_mm, a, theta, m=41):
    """Each emitter a Gaussian spherical wave from (x, y, -150). A detector point maps back through the mirrors to the
    input space; the path is the straight distance there. Exact, beyond any small-angle step."""
    chain_a, chain_b = ref.mich_chains(m1_y=100.0 + offset_mm)
    emitters_x = ref.midpoints(a[0], m if a[0] > 0 else 1)
    emitters_y = ref.midpoints(a[1], m if a[1] > 0 else 1)
    k = 2.0 * np.pi / ref.LAM_G
    ia = np.zeros(pts.shape[:2])
    ib = np.zeros(pts.shape[:2])
    mu = np.zeros(pts.shape[:2], dtype=complex)
    back = []
    for chain in (chain_a, chain_b):
        p = pts
        for mirror in reversed(chain):
            n = ref._unit(mirror.normal)
            p = p - 2.0 * ((p - np.asarray(mirror.point)) @ n)[..., None] * n
        back.append(p)
    for xe in emitters_x:
        for ye in emitters_y:
            e = np.array([xe, ye, -150.0])
            fields = []
            for p in back:
                d = p - e
                r = np.linalg.norm(d, axis=-1)
                ang = np.arccos(np.clip(d[..., 2] / r, -1.0, 1.0))
                amp = np.exp(-(ang**2) / theta**2) / r
                fields.append((amp, r))
            (aa, ra), (ab, rb) = fields
            ia += aa * aa
            ib += ab * ab
            mu += aa * ab * np.exp(-1j * k * (ra - rb))
    return ia, ib, mu


def run_bare():
    rows = []
    for offset in (0.0, 0.05, 0.5, 2.0, 5.0, 10.0):
        scene = resolved(bare_scene(offset))
        pts = ec_pixels(scene)
        stride = 4
        ia, ib, mu = bare_truth(pts[::stride, ::stride], offset, (1.0, 1.0), 0.02)
        v_true = ref.v_pixel(ia, ib, mu)
        tot = ia + ib
        lit = tot >= 0.1 * tot.max()
        row = {
            "M1_offset_mm": offset,
            "OPD_mm": 2 * offset,
            "V_true_centre": round(float(v_true[v_true.shape[0] // 2, v_true.shape[1] // 2]), 4),
            "V_true_lit_range": [round(float(v_true[lit].min()), 3), round(float(v_true[lit].max()), 3)],
        }
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}: {p.reason}"[:100]
                continue
            pa, pb = p.arm_intensity
            v = mt.v_map_from_mutual(p.mutual, pa, pb)[::stride, ::stride]
            row[f"V_centre_{tier}"] = round(float(v[v.shape[0] // 2, v.shape[1] // 2]), 4)
            row[f"pixel_max_err_{tier}"] = round(float(np.abs(v - v_true)[lit].max()), 3)
            row[f"badges_{tier}"] = list(p.badges)
        rows.append(row)
    return rows


def ec_pixels(scene):
    det = e3.scene_detector(scene)
    xs, ys = det.axes_xy()
    d = scene.detector
    ex = np.asarray(d.u_axis, dtype=float)
    nd = np.asarray(d.normal, dtype=float)
    ey = np.cross(nd, ex)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.asarray(d.position, dtype=float)[None, None, :] + xx[..., None] * ex + yy[..., None] * ey


# --- extended emitter + tilted mirror ------------------------------------------------------------------------------------
def run_tilt():
    rows = []
    for alpha, a, fwhm_nm in ((1.0, 0.2, 0.0), (2.0, 0.2, 0.0), (2.0, 1.0, 0.0), (2.0, 0.2, 30.0)):
        base = s_t(alpha)
        src = replace(base.source, emitter_mm=(a, a), fwhm_um=fwhm_nm * 1e-3)
        scene = resolved(replace(base, source=src))
        pts = ec_pixels(scene)
        stride = 8
        chain_a, chain_b = ref.mich_chains(tilt_rad=alpha * 1e-3, tilt_axis=(1.0, 0.0, 0.0))
        d = scene.detector
        det = {
            "P": pts[::stride, ::stride],
            "ex": np.asarray(d.u_axis, float),
            "ey": np.cross(np.asarray(d.normal, float), np.asarray(d.u_axis, float)),
            "nd": np.asarray(d.normal, float),
        }
        sig, ws = (
            (np.array([1.0 / ref.LAM_G]), np.array([1.0]))
            if not fwhm_nm
            else ref.spectrum_gaussian(ref.LAM_G, fwhm_nm * 1e-6, 25)
        )
        ia, ib, mu = ref.collimated_maps(
            chain_a,
            chain_b,
            (0.0, 0.0, -50.0),
            (0, 0, 1),
            (1, 0, 0),
            (0, 1, 0),
            100.0,
            a,
            a,
            41,
            41,
            2.0,
            det,
            sigma=sig,
            w_sigma=ws,
        )
        v_true = ref.v_pixel(ia, ib, mu)
        tot = ia + ib
        lit = tot >= 0.1 * tot.max()
        shear = 2.0 * alpha * 1e-3 * 150.0
        row = {
            "alpha": alpha,
            "a": a,
            "fwhm_nm": fwhm_nm,
            "u_expected": round(a * shear / (ref.LAM_G * 100.0), 3),
            "V_true_lit_range": [round(float(v_true[lit].min()), 3), round(float(v_true[lit].max()), 3)],
        }
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}: {p.reason}"[:100]
                continue
            pa, pb = p.arm_intensity
            v = mt.v_map_from_mutual(p.mutual, pa, pb)[::stride, ::stride]
            row[f"pixel_max_err_{tier}"] = round(float(np.abs(v - v_true)[lit].max()), 3)
            row[f"pixel_mean_err_{tier}"] = round(float(np.abs(v - v_true)[lit].mean()), 4)
            row[f"contrast_range_{tier}"] = (
                [round(float(np.min(p.contrast)), 3), round(float(np.max(p.contrast)), 3)]
                if hasattr(p.contrast, "shape")
                else p.contrast
            )
        rows.append(row)
    return rows


# --- the clock ------------------------------------------------------------------------------------------------------------
def thread_cpu_and_names(fn):
    """Run fn on this thread, count which threads took FFT work and how much CPU the process used per wall second."""
    import psutil

    proc = psutil.Process()
    used = Counter()
    real_split = wfft.thread_map

    def spy(work, items):
        todo = list(items)
        used["thread_map k"] = max(used["thread_map k"], min(wfft.fft_threads(), len(todo)))

        def wrapped(x):
            used[threading.current_thread().name.split("_")[0]] += 1
            return work(x)

        return real_split(wrapped, todo)

    wfft.thread_map = spy
    t_cpu = proc.cpu_times()
    start = time.perf_counter()
    try:
        result = fn()
    finally:
        wfft.thread_map = real_split
    wall = time.perf_counter() - start
    t2 = proc.cpu_times()
    cpu = (t2.user - t_cpu.user) + (t2.system - t_cpu.system)
    return result, {
        "wall_ms": round(wall * 1e3),
        "cpu_over_wall": round(cpu / wall, 2),
        "threads_that_ran_fft_tasks": dict(used),
    }


def run_official():
    """``common._held.perf = True`` is what an official section sets. No lock and no OPTRAY_BENCH_OFFICIAL here."""
    out = {"OPTRAY_BENCH_OFFICIAL": common.official()}
    blas = common._openblas()
    out["openblas_threads_outside"] = [get() for get, _ in blas]
    common._held.perf = True
    try:
        with common.cpu_slots(1) as slots:
            out["slots_in_official_branch"] = slots
            out["fft_threads_in_official_branch"] = wfft.fft_threads()
            import scipy.fft

            out["scipy_workers"] = scipy.fft.get_workers()
            out["openblas_threads_inside"] = [get() for get, _ in blas]
            seen = {}

            def probe(x):
                seen[x] = wfft.fft_threads()
                return x

            e3._parallel(probe, (0, 1))
            out["fft_threads_seen_by_each_arm"] = seen
            for label, scene in (("S-T a=2", resolved(s_t(2.0))), ("S-L", resolved(s_l()))):
                for tier, fn in e3.TIERS:
                    wfft.clear_caches()
                    _, info = thread_cpu_and_names(lambda f=fn, s=scene: f(s))
                    out[f"{label} {tier}"] = info
    finally:
        common._held.perf = False
    # the provisional branch for contrast
    with common._thread_limits(1):
        out["fft_threads_under_slot_limit"] = wfft.fft_threads()
        out["openblas_threads_under_slot_limit"] = [get() for get, _ in blas]
    return out


def run_cold():
    out = {}
    scene = resolved(s_t(2.0))
    with common.timed_section() as rec:
        # warm the kernel cache first, then ask what a sample starts from
        e3.preview_t1(scene)
        before = wfft.kernel_cache.info().entries
        entries = []
        for _ in range(3):
            with rec.sample():
                entries.append(wfft.kernel_cache.info().entries)
                e3.preview_t1(scene)
        out["kernel_entries_before_first_sample"] = before
        out["kernel_entries_at_each_sample_start"] = entries
    out["samples_ms"] = [round(s) for s in rec.samples_ms]
    out["clear_hooks_registered"] = len(wfft._clear_hooks)
    # what else lives across samples, from the modules in the path: lru caches with their hit counts
    import functools  # noqa: F401
    import gc

    caches = []
    for obj in gc.get_objects():
        if type(obj).__name__ == "_lru_cache_wrapper":
            info = obj.cache_info()
            mod = getattr(obj, "__module__", "")
            if info.currsize and (mod.startswith("optray") or mod.startswith("proto")):
                caches.append((f"{mod}.{getattr(obj, '__qualname__', '?')}", info.hits, info.misses, info.currsize))
    out["lru_caches_alive_in_path"] = sorted(caches)
    # a planted delay through run_timing itself: the lane's control measures its own loop instead
    real = e3.TIERS

    def slow(s, **kw):
        time.sleep(0.25)
        return e3.preview_t0(s, **kw)

    e3.TIERS = (("T0", slow),)
    # run_timing takes cpu_slots(1): the run is under 20 s, so this says "held" rather than wait hours in the queue
    os.environ["OPTRAY_BENCH_SLOTS_HELD"] = "1"
    try:
        table, _ = e3.run_timing([("S-T a=2", lambda: s_t(2.0))], 3, t1_only=())
    finally:
        e3.TIERS = real
        del os.environ["OPTRAY_BENCH_SLOTS_HELD"]
    row = table["table"]["S-T a=2"]["T0"]
    out["planted_250ms_through_run_timing"] = {
        "p95_ms": round(row["p95_ms"]),
        "fails_limit": row["p95_ms"] > e3.LIMIT_MS,
    }
    return out


def run_fresh():
    """Times in this fresh process: imports done, the scene resolved before the clock, as the lane's clock has it."""
    out = {}
    scene = resolved(s_t(2.0))
    t0_times, t1_times = [], []
    for _ in range(4):
        wfft.clear_caches()
        start = time.perf_counter()
        e3.preview_t0(scene)
        t0_times.append(round(1e3 * (time.perf_counter() - start)))
    out["T0_first_then_later_ms"] = t0_times
    for _ in range(4):
        wfft.clear_caches()
        start = time.perf_counter()
        e3.preview_t1(scene)
        t1_times.append(round(1e3 * (time.perf_counter() - start)))
    out["T1_first_then_later_ms"] = t1_times
    return out


def main(argv):
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what = argv[0]
    table = {
        "fit24": run_fit24,
        "focus": run_focus,
        "coarse": run_coarse,
        "sml": run_sml,
        "bare": run_bare,
        "tilt": run_tilt,
        "official": run_official,
        "cold": run_cold,
        "fresh": run_fresh,
    }
    if what == "official":  # this one must see the budget, so no thread limit around it
        out = {what: table[what]()}
    else:
        with common._thread_limits(1) if short else common.cpu_slots(1):
            out = {what: table[what]()}
    json.dump(
        out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
