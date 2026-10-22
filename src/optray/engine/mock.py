"""Deterministic GUI-development stand-in for the real engine session (plan §4A.3, W0-mock).

``MockSession`` satisfies ``SessionProtocol`` without any real optics: an analytic Gaussian beam
through a fake thin lens (f = 50 mm) gives the sections, a fake biconvex lens gives the side view and
lens data, and the LED / mask paths emit seeded progressive accumulations from a worker thread.

Fake world (all mm, s = unfolded axis coordinate): object plane at s = -100, biconvex N-BK7 lens
(centre thickness 5, EFL 50) with V1 at s = 0, image plane at the paraxial focus. The session starts
already "opened" on this lens with a He-Ne laser (w0 = 1 mm, waist at the object plane).

Threading: every public method may be called from any thread. Session state lives behind one lock;
section/side-view math is pure. Background work (cache rebuild, LED, mask) runs on one daemon thread
per task and calls back from that thread. A newer generation cancels older work.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import (
    ENVELOPE_MIN_SAMPLES,
    HEARTBEAT_S,
    OUTLINE_SAMPLES,
    S_CLAMPED_WARNING,
    BeamEnvelope,
    CacheCallback,
    CacheState,
    CacheStatus,
    FanKind,
    Generation,
    LensDataRow,
    LensDataView,
    ParaxialSummary,
    ProgressCallback,
    ProgressKind,
    ProgressUpdate,
    SectionResult,
    SectionTier,
    SideViewData,
    SideViewPlane,
    SourceDefaults,
    SurfaceOutline,
)
from optray.contracts.optics_types import Cardinal, Frame, RayFailure
from optray.contracts.source_imaging_types import (
    ABBE_POINTS_DEFAULT,
    LaserSource,
    LedSource,
    Mask,
    PointSource,
    Source,
)
from optray.contracts.wave_types import GridSpec, SurfaceModel, WaveWarning
from optray.contracts.zmx_types import (
    LensSystem,
    LoadResult,
    build_system,
    make_surface,
)

# --- fake lens -----------------------------------------------------------------

WL_UM = 0.6328
N_GLASS = 1.5151  # N-BK7 at 632.8 nm
F_MM = 50.0
CENTER_T_MM = 5.0
SEMI_MM = 12.5
OBJECT_DIST_MM = 100.0
ENPD_MM = 10.0
GLASS = "N-BK7"
_STEPS = 10  # progressive updates until done
_TICK_S = HEARTBEAT_S / 2  # worker wake interval; heartbeats are emitted at this pace

_RT = CENTER_T_MM / N_GLASS  # reduced centre thickness
_PHI = (1.0 - math.sqrt(1.0 - _RT / F_MM)) / _RT  # per-surface power for EFL = F_MM
R1_MM = (
    N_GLASS - 1.0
) / _PHI  # biconvex, R2 = -R1, solved so the thick-lens EFL is exactly F_MM

_M1 = np.array([[1.0, 0.0], [-_PHI, 1.0]])  # reduced [y, nθ] refraction
_MT = np.array([[1.0, CENTER_T_MM / N_GLASS], [0.0, 1.0]])
_M_SYS = _M1 @ _MT @ _M1
_C = float(_M_SYS[1, 0])
_EFL = -1.0 / _C
_BFL = -float(_M_SYS[0, 0]) / _C
_FFL = float(_M_SYS[1, 1]) / _C
_S1, _S2, _S0 = 0.0, CENTER_T_MM, -OBJECT_DIST_MM
_S_IMG = _S2 + _BFL
_H_S = _S1 + (float(_M_SYS[1, 1]) - 1.0) / _C
_HP_S = _S2 + (1.0 - float(_M_SYS[0, 0])) / _C
_S_LENS = CENTER_T_MM / 2.0  # thin lens used for the beam

DEFAULT_SOURCE = LaserSource(
    wl_um=WL_UM, w0_mm=(1.0, 1.0), waist_s_mm=_S0, m2=(1.0, 1.0)
)


def _frame_at(s: float) -> Frame:
    return Frame(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, s),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


def _cardinal(axis: str) -> Cardinal:
    return Cardinal(
        efl_mm=_EFL,
        bfl_mm=_BFL,
        ffl_mm=_FFL,
        h_s_mm=_H_S,
        hp_s_mm=_HP_S,
        axis=axis,
        wl_um=WL_UM,  # type: ignore[arg-type]
    )


def _fake_system(
    path: Path | None = None,
    name: str = "MOCK-BICONVEX-F50",
    object_mm: float = OBJECT_DIST_MM,
) -> LensSystem:
    def surf(
        i: int,
        curv: float,
        thick: float,
        glass: str | None,
        semi: float,
        stop: bool = False,
    ):
        return make_surface(
            i,
            curv=curv,
            thickness=thick,
            glass_name=glass,
            semi_diameter=semi,
            semi_diameter_auto=False,
            is_stop=stop,
        )

    return build_system(
        (
            surf(0, 0.0, object_mm, None, 0.0),
            surf(1, 1.0 / R1_MM, CENTER_T_MM, GLASS, SEMI_MM, True),
            surf(2, -1.0 / R1_MM, _BFL, None, SEMI_MM),
            surf(3, 0.0, 0.0, None, SEMI_MM),
        ),
        name=name, note="W0-mock synthetic lens", wavelengths_um=(WL_UM,), enpd_mm=ENPD_MM, gcat=("SCHOTT",),
        source_path=path or Path("mock.zmx"), encoding="utf-8",
    )  # fmt: skip


def _source_wl(source: Source | None) -> float:
    if isinstance(source, LedSource):
        return source.spectrum.center_um
    return source.wl_um if source is not None else WL_UM


def _sag(rho: NDArray[np.float64]) -> NDArray[np.float64]:
    return R1_MM - np.sqrt(R1_MM**2 - np.minimum(rho, SEMI_MM * 1.2) ** 2)


# --- analytic beam -------------------------------------------------------------


def _beam_radius(
    s: NDArray[np.float64] | float, w0: float, waist_s: float, m2: float, wl_um: float
) -> NDArray[np.float64]:
    """1/e² radius (mm) of an M²-beam through the thin lens at ``_S_LENS`` (q-parameter ABCD)."""
    lam = m2 * wl_um * 1e-3
    z_r = math.pi * w0 * w0 / lam
    q_lens = complex(_S_LENS - waist_s, z_r)
    q_after = 1.0 / (1.0 / q_lens - 1.0 / F_MM)
    s = np.asarray(s, dtype=np.float64)
    inv_q = np.where(
        s < _S_LENS, 1.0 / (s - waist_s + 1j * z_r), 1.0 / (q_after + (s - _S_LENS))
    )
    return np.sqrt(-lam / (math.pi * inv_q.imag))


def _laser_of(source: Source | None) -> LaserSource:
    return source if isinstance(source, LaserSource) else DEFAULT_SOURCE


@lru_cache(maxsize=8)
def _axis(n: int) -> NDArray[np.float64]:
    """Normalised pixel coordinates u = x / w for a window of 8 w (read-only, shared)."""
    a = (np.arange(n) - n / 2) * (8.0 / n)
    a.setflags(write=False)
    return a


# --- session -------------------------------------------------------------------


class _Task:
    __slots__ = ("event", "gen", "kind", "thread")

    def __init__(self, gen: Generation, kind: str) -> None:
        self.gen = gen
        self.kind = kind
        self.event = threading.Event()
        self.thread: threading.Thread | None = None


class MockSession:
    """Fake ``SessionProtocol`` implementation. ``step_s`` is the pause between progressive updates
    (0 for instant tests)."""

    def __init__(self, *, step_s: float = 0.05) -> None:
        self._lock = threading.RLock()
        self._step_s = step_s
        self._gen: Generation = 0
        self._system: LensSystem | None = _fake_system()
        self._source: Source | None = DEFAULT_SOURCE
        self._object_distance = OBJECT_DIST_MM
        self._grid = GridSpec()
        self._surface_model: SurfaceModel = "ray"
        self._cache = CacheStatus(0, "ready", "mock")
        self._tasks: dict[int, _Task] = {}
        self._closed = False

    # -- state ------------------------------------------------------------------

    @property
    def system(self) -> LensSystem | None:
        with self._lock:
            return self._system

    @property
    def source(self) -> Source | None:
        with self._lock:
            return self._source

    @property
    def generation(self) -> Generation:
        with self._lock:
            return self._gen

    def _bump(self) -> Generation:
        """Increment the generation and cancel all older tasks (F-mock-7). Holds the lock."""
        self._gen += 1
        for t in self._tasks.values():
            t.event.set()
        return self._gen

    def _cancel_kind(self, kind: str) -> None:
        for t in self._tasks.values():
            if t.kind == kind:
                t.event.set()

    def _bump_state(self) -> Generation:
        with self._lock:
            gen = self._bump()
            self._cache = CacheStatus(gen, "ready", "mock")
            return gen

    def open_lens(self, path: Path) -> LoadResult:
        path = Path(path)
        with self._lock:
            self._system = _fake_system(path, name=path.stem or "MOCK")
            self._source = DEFAULT_SOURCE
            self._object_distance = OBJECT_DIST_MM
            system = self._system
            self._bump_state()
        return LoadResult(
            ok=True,
            system=system,
            message=f"mock: {path.name}",
            warnings=("mock lens, file not read",),
        )

    def set_system(self, system: LensSystem) -> Generation:
        with self._lock:
            self._system = system
            return self._bump_state()

    def zmx_defaults(self) -> SourceDefaults | None:
        with self._lock:
            if self._system is None:
                return None
            return SourceDefaults(
                wl_um=WL_UM, object_distance_mm=OBJECT_DIST_MM, beam_diameter_mm=ENPD_MM
            )

    def set_source(self, source: Source) -> Generation:
        with self._lock:
            self._source = source
            if isinstance(source, LedSource | PointSource):  # D12: last write wins
                self._object_distance = source.distance_mm
            return self._bump_state()

    def set_object_distance(self, distance_mm: float) -> Generation:
        with self._lock:
            self._object_distance = distance_mm
            if isinstance(self._source, LedSource | PointSource):
                self._source = dataclasses.replace(
                    self._source, distance_mm=distance_mm
                )
            return self._bump_state()

    def set_grid(self, grid: GridSpec) -> Generation:
        with self._lock:
            self._grid = grid
            return self._bump_state()

    def set_surface_model(self, model: SurfaceModel) -> Generation:
        with self._lock:
            self._surface_model = model
            return self._bump_state()

    # -- cache ------------------------------------------------------------------

    def cache_status(self) -> CacheStatus:
        with self._lock:
            return self._cache

    def s_range(self) -> tuple[float, float]:
        with self._lock:
            return self._s_range_locked()

    def _s_range_locked(self) -> tuple[float, float]:
        """[ray start s (F-gui-7), image plane s]."""
        src = self._source
        if isinstance(src, LedSource | PointSource) and math.isfinite(src.distance_mm):
            start = -src.distance_mm
        elif isinstance(src, LaserSource):
            start = min(src.waist_s_mm, -10.0)
        else:
            start = min(-0.2 * _S_IMG, -10.0)
        return (start, _S_IMG)

    def rebuild_cache(self, on_status: CacheCallback | None = None) -> Generation:
        with self._lock:
            gen = self._bump()
            self._cache = CacheStatus(gen, "building_preview", "256² preview")
            task = self._register(gen, "cache")
        t0 = time.perf_counter()

        def run() -> None:
            steps: tuple[tuple[CacheState, str], ...] = (
                ("building_preview", "256² preview"),
                ("preview_ready", "preview ready"),
                ("building_full", "512² full"),
                ("ready", "ready"),
            )
            try:
                for state, msg in steps:
                    status = CacheStatus(gen, state, msg, time.perf_counter() - t0)
                    with self._lock:
                        if self._gen == gen:
                            self._cache = status
                    if not self._emit(on_status, status):
                        return
                    if state != "ready" and task.event.wait(self._step_s):
                        cancelled = CacheStatus(
                            gen, "cancelled", "cancelled", time.perf_counter() - t0
                        )
                        with self._lock:
                            if self._gen == gen:
                                self._cache = cancelled
                        self._emit(on_status, cancelled)
                        return
            finally:
                self._unregister(task)

        self._launch(task, run)
        return gen

    # -- sections / views -------------------------------------------------------

    def section_at(self, s_mm: float, *, tier: SectionTier = "auto") -> SectionResult:
        with self._lock:
            gen, source, grid = self._gen, self._source, self._grid
            lo, hi = self._s_range_locked()
            full_ready = self._cache.state == "ready"
        warnings: list[WaveWarning] = []
        s_cl = min(max(float(s_mm), lo), hi)
        if s_cl != float(s_mm):
            warnings.append(("s_clamped", S_CLAMPED_WARNING))
        preview = tier == "preview" or not full_ready
        n = grid.preview_n if preview else grid.n
        las = _laser_of(source)
        w_id = tuple(
            float(
                _beam_radius(s_cl, las.w0_mm[i], las.waist_s_mm, las.m2[i], las.wl_um)
            )
            for i in (0, 1)
        )
        # fake wave-optics departures: slight ellipticity plus a diffraction ring at 1.7 w
        w_wv = (w_id[0] * 1.02, w_id[1] * 0.98)
        u = _axis(n)
        dx, dy = 8.0 * w_id[0] / n, 8.0 * w_id[1] / n
        ux = u[None, :] * (w_id[0] / w_wv[0])
        uy = u[:, None] * (w_id[1] / w_wv[1])
        peak_id = 2.0 / (math.pi * w_id[0] * w_id[1])
        peak_wv = 2.0 / (math.pi * w_wv[0] * w_wv[1])
        ideal = (
            peak_id * np.exp(-2.0 * u[None, :] ** 2) * np.exp(-2.0 * u[:, None] ** 2)
        )
        r = np.sqrt(ux * ux + uy * uy)
        wave = peak_wv * np.exp(-2.0 * r * r) + (0.04 * peak_wv) * np.exp(
            -(((r - 1.7) / 0.2) ** 2)
        )
        if min(w_id) < 0.02:
            warnings.append(("near_caustic", "초점 부근: 단면이 매우 작음"))
        if (
            0.0 <= s_cl <= CENTER_T_MM
        ):  # inside the lens: glass between the two sag surfaces
            rho = np.hypot(u[None, :] * w_id[0], u[:, None] * w_id[1])
            medium = (
                (_sag(rho) <= s_cl)
                & (s_cl <= CENTER_T_MM - _sag(rho))
                & (rho <= SEMI_MM)
            )
        else:
            medium = np.zeros((n, n), dtype=np.bool_)
        return SectionResult(
            s_mm=s_cl, generation=gen, wave=wave, ideal=ideal, medium_mask=medium,
            dx_mm=dx, dy_mm=dy, frame=_frame_at(s_cl), radius_wave_mm=w_wv, radius_ideal_mm=w_id,
            is_preview=preview, warnings=tuple(warnings),
        )  # fmt: skip

    def side_view(
        self,
        n_rays: int = 11,
        *,
        fields: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
        fan: FanKind = "meridional",
        plane: SideViewPlane = "yz",
    ) -> SideViewData:
        if n_rays < 1:
            raise ValueError("n_rays must be >= 1")
        if not fields:
            raise ValueError("fields must not be empty")
        with self._lock:
            gen, src, d = self._gen, self._source, self._object_distance
            s_start, s_end = self._s_range_locked()
        ax = 1 if plane == "yz" else 0  # transverse component shown in the (s, h) view
        point_like = isinstance(src, LedSource | PointSource) and math.isfinite(d)
        if fan == "meridional":
            hh = (
                np.linspace(-1.0, 1.0, n_rays) * 0.8 * SEMI_MM
                if n_rays > 1
                else np.zeros(1)
            )
            pup = np.zeros((n_rays, 2))
            pup[:, ax] = hh
        else:  # sunflower pattern over the pupil
            i = np.arange(n_rays)
            rad = 0.8 * SEMI_MM * np.sqrt((i + 0.5) / n_rays)
            pup = np.stack(
                [rad * np.cos(i * 2.399963), rad * np.sin(i * 2.399963)], axis=1
            )
        nf = len(fields)
        k = n_rays * nf
        p = np.tile(pup, (nf, 1))
        ray_field = np.repeat(np.arange(nf, dtype=np.int64), n_rays)
        off = np.asarray(fields, dtype=np.float64)[
            ray_field
        ]  # object point (mm) or field angle (deg)
        rho_p = np.hypot(p[:, 0], p[:, 1])
        z1 = _S1 + _sag(rho_p)
        if point_like:
            t0 = off
            t1 = off + (p - off) * ((z1 - s_start) / (0.0 - s_start))[:, None]
            tgt = off * self.paraxial().magnification
        else:
            tan = np.tan(np.radians(off))
            t0 = p + tan * s_start
            t1 = p + tan * z1[:, None]
            tgt = tan * _EFL
        t2, z2 = t1.copy(), np.full(k, _S2)
        for _ in range(4):  # ray from surface 1 toward the image point meets surface 2
            t2 = t1 + (tgt - t1) * ((z2 - z1) / (s_end - z1))[:, None]
            z2 = _S2 - _sag(np.hypot(t2[:, 0], t2[:, 1]))
        t3 = (
            tgt + 0.004 * p * (rho_p**2)[:, None] / SEMI_MM**2
        )  # fake spherical aberration
        ts = np.stack([t0, t1, t2, t3], axis=1)  # (K, 4, 2) global (x, y)
        zs = np.stack([np.full(k, s_start), z1, z2, np.full(k, s_end)], axis=1)
        paths = np.concatenate([ts, zs[..., None]], axis=2)
        fail_surf = np.full(k, -1, dtype=np.int64)
        fail_reason = np.zeros(k, dtype=np.int8)
        for row in (1, 2, 3):
            clip = (fail_surf < 0) & (np.hypot(ts[:, row, 0], ts[:, row, 1]) > SEMI_MM)
            fail_surf[clip] = row
            fail_reason[clip] = int(RayFailure.VIGNETTED)
            paths[clip, row + 1 :] = np.nan
        sh = np.stack([paths[..., 2], paths[..., ax]], axis=2)

        yy = np.linspace(-SEMI_MM, SEMI_MM, OUTLINE_SAMPLES)
        sag = _sag(np.abs(yy))

        def outline(idx: int, z: NDArray[np.float64]) -> SurfaceOutline:
            glob = np.zeros((OUTLINE_SAMPLES, 3))
            glob[:, ax] = yy
            glob[:, 2] = z
            return SurfaceOutline(idx, glob, np.stack([z, yy], axis=1), SEMI_MM)

        outlines = (
            outline(1, _S1 + sag),
            outline(2, _S2 - sag),
            outline(3, np.full(OUTLINE_SAMPLES, _S_IMG)),
        )
        o1, o2 = outlines[0].points_sh, outlines[1].points_sh
        poly = np.concatenate(
            [o1, o2[::-1], o1[:1]], axis=0
        )  # closed; rims are the h = +-SEMI joins
        env = None
        if not isinstance(src, LedSource):
            las = _laser_of(src)
            s_env = np.linspace(s_start, s_end, ENVELOPE_MIN_SAMPLES)
            env = BeamEnvelope(
                s_env,
                _beam_radius(s_env, las.w0_mm[0], las.waist_s_mm, las.m2[0], las.wl_um),
                _beam_radius(s_env, las.w0_mm[1], las.waist_s_mm, las.m2[1], las.wl_um),
            )
        return SideViewData(
            outlines=outlines,
            vertex_frames=tuple(_frame_at(s) for s in (_S0, _S1, _S2, _S_IMG)),
            vertex_s_mm=(-d, _S1, _S2, _S_IMG),
            ray_paths=paths,
            ray_sh=sh,
            ray_valid=fail_surf < 0,
            ray_field=ray_field,
            ray_fail_surface=fail_surf,
            ray_fail_reason=fail_reason,
            gap_media=(None, GLASS, None, None),
            element_polygons=(poly,),
            envelope=env,
            s_range=(s_start, s_end),
            generation=gen,
            plane=plane,
        )

    def paraxial(self) -> ParaxialSummary:
        with self._lock:
            d, wl = self._object_distance, _source_wl(self._source)
        so = -(d + _H_S)  # object relative to H (negative, Gaussian convention)
        if math.isinf(d):
            image_s, mag = _HP_S + _EFL, 0.0
        else:
            si = 1.0 / (1.0 / _EFL + 1.0 / so)
            image_s, mag = _HP_S + si, si / so
        return ParaxialSummary(
            wl_um=wl, cardinal_x=_cardinal("x"), cardinal_y=_cardinal("y"), object_distance_mm=d,
            image_s_mm=image_s, magnification=mag,
        )  # fmt: skip

    def lens_data(self) -> LensDataView:
        with self._lock:
            d = self._object_distance
        rows = (
            LensDataRow(0, "STANDARD", math.inf, d, None, None, None, 0.0, 0.0, False),
            LensDataRow(
                1,
                "STANDARD",
                R1_MM,
                CENTER_T_MM,
                GLASS,
                "exact",
                N_GLASS,
                SEMI_MM,
                0.0,
                True,
            ),
            LensDataRow(
                2, "STANDARD", -R1_MM, _BFL, None, None, None, SEMI_MM, 0.0, False
            ),
            LensDataRow(
                3, "STANDARD", math.inf, 0.0, None, None, None, SEMI_MM, 0.0, False
            ),
        )
        mats = (
            ("S1 refraction", _M1.copy()),
            ("gap", _MT.copy()),
            ("S2 refraction", _M1.copy()),
            ("lens", _M_SYS.copy()),
        )
        return LensDataView(
            rows=rows,
            paraxial=self.paraxial(),
            element_matrices_e1=mats,
            warnings=("mock data",),
        )

    # -- progressive jobs -------------------------------------------------------

    def start_led_section(
        self, s_mm: float, on_progress: ProgressCallback
    ) -> Generation:
        with self._lock:
            led = self._source if isinstance(self._source, LedSource) else None
            gen = self._gen
            self._cancel_kind("led")
            task = self._register(gen, "led")
        ex, ey = led.emitter_mm if led else (1.0, 1.0)
        rng = np.random.default_rng(1234)
        sigma = 0.06
        state: dict[str, object] = {}

        def step(k: int) -> tuple[NDArray[np.float64], float, float, bool]:
            n = 256 if k <= 3 else 512
            window = 4.0
            px = (np.arange(n) - n / 2) * (window / n)
            if (
                state.get("n") != n
            ):  # preview -> full: restart the accumulator on the finer grid
                state.update(n=n, acc=np.zeros((n, n)), count=0)
            pts = (rng.random((60, 2)) - 0.5) * np.array([ex, ey]) * 0.3
            gx = np.exp(-0.5 * ((px[None, :] - pts[:, :1]) / sigma) ** 2)
            gy = np.exp(-0.5 * ((px[None, :] - pts[:, 1:]) / sigma) ** 2)
            acc = state["acc"]
            assert isinstance(acc, np.ndarray)
            acc += gy.T @ gx
            state["count"] = int(state["count"]) + 60  # type: ignore[call-overload]
            return acc / int(state["count"]), window / n, window / n, k <= 3  # type: ignore[call-overload]

        self._launch(
            task,
            lambda: self._run_progressive(
                "led", task, on_progress, step, _STEPS, _STEPS
            ),
        )
        return gen

    def start_mask_imaging(
        self,
        mask: Mask,
        out_s_mm: float,
        on_progress: ProgressCallback,
        *,
        n_points: int = ABBE_POINTS_DEFAULT,
    ) -> Generation:
        with self._lock:
            gen = self._gen
            self._cancel_kind("mask")
            task = self._register(gen, "mask")
        t = np.asarray(mask.t)
        stride = max(1, math.ceil(max(t.shape) / 256))
        inten = np.abs(t[::stride, ::stride]).astype(np.float64) ** 2
        rng = np.random.default_rng(4321)
        acc = np.zeros_like(inten)
        count = [0]

        def step(k: int) -> tuple[NDArray[np.float64], float, float, bool]:
            blur = max(
                1, round(6 * (1.0 - 0.8 * k / _STEPS))
            )  # shrinks: image sharpens
            for _ in range(5):
                dy, dx = rng.integers(-blur, blur + 1, size=2)
                np.add(acc, np.roll(inten, (int(dy), int(dx)), axis=(0, 1)), out=acc)
                count[0] += 1
            return acc / count[0], mask.dx_mm * stride, mask.dy_mm * stride, k <= 2

        self._launch(
            task,
            lambda: self._run_progressive(
                "mask", task, on_progress, step, _STEPS, max(1, n_points)
            ),
        )
        return gen

    def _run_progressive(
        self,
        kind: ProgressKind,
        task: _Task,
        cb: ProgressCallback,
        step: Callable[[int], tuple[NDArray[np.float64], float, float, bool]],
        steps: int,
        n_total: int,
    ) -> None:
        last_progress, last_done, dx, dy = 0.0, 0, 0.0, 0.0

        def update(
            image: NDArray[np.float64] | None,
            preview: bool,
            done: bool,
            cancelled: bool = False,
        ) -> bool:
            msg = "cancelled" if cancelled else ("done" if done else "")
            return self._emit(
                cb,
                ProgressUpdate(
                    kind,
                    task.gen,
                    last_progress,
                    last_done,
                    n_total,
                    image,
                    dx,
                    dy,
                    preview,
                    done,
                    cancelled,
                    msg,
                ),
            )

        try:
            for k in range(1, steps + 1):
                if task.event.is_set():
                    update(None, True, True, cancelled=True)
                    return
                image, dx, dy, preview = step(k)
                last_progress, last_done = k / steps, round(n_total * k / steps)
                if not update(image, preview, k == steps):
                    return
                if k == steps:
                    return
                deadline = time.perf_counter() + self._step_s
                while (remaining := deadline - time.perf_counter()) > 0:
                    if task.event.wait(min(_TICK_S, remaining)):
                        update(None, preview, True, cancelled=True)
                        return
                    if not update(None, preview, False):  # heartbeat
                        return
        finally:
            self._unregister(task)

    # -- lifecycle --------------------------------------------------------------

    def cancel(self, generation: Generation | None = None, kind: ProgressKind | None = None) -> None:
        """v1.12: ``kind`` narrows the cancel to one task kind ("cache", "led", "mask")."""
        with self._lock:
            for t in self._tasks.values():
                if (generation is None or t.gen == generation) and (kind is None or t.kind == kind):
                    t.event.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            tasks = list(self._tasks.values())
            for t in tasks:
                t.event.set()
        for t in tasks:
            if t.thread is not None and t.thread is not threading.current_thread():
                t.thread.join(timeout=1.0)

    # -- helpers ----------------------------------------------------------------

    def _register(self, gen: Generation, kind: str) -> _Task:
        task = _Task(gen, kind)
        with self._lock:
            self._tasks[id(task)] = task
        return task

    def _unregister(self, task: _Task) -> None:
        with self._lock:
            self._tasks.pop(id(task), None)

    def _launch(self, task: _Task, fn: Callable[[], None]) -> None:
        th = threading.Thread(
            target=fn, name=f"mock-{task.kind}-{task.gen}", daemon=True
        )
        task.thread = th
        th.start()

    @staticmethod
    def _emit(cb: Callable[..., None] | None, payload: object) -> bool:
        """Invoke a callback; False if it raised (the task then stops quietly)."""
        if cb is None:
            return True
        try:
            cb(payload)
        except Exception:  # noqa: BLE001
            return False
        return True
