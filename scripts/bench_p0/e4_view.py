"""E4: pygfx inside PySide6, GPU tracing with branching, 60 fps during a drag (plan row 408, 172-174, 343-346, 380).

Re-run from a clean checkout, nothing else needed::

    uv run python scripts/bench_p0/e4_view.py                       # a real window for about a minute
    uv run python scripts/bench_p0/e4_view.py --soak                # one long drag in a real window, 40 s at most
    uv run python scripts/bench_p0/e4_view.py --offscreen           # no window, smoke test, results outside the repo
    OPTRAY_BENCH_QUICK=1 uv run python scripts/bench_p0/e4_view.py  # the same

A real run drops ``QT_QPA_PLATFORM`` by itself, so ``run_all.py`` and an environment set to ``offscreen`` still get
real numbers; the display must be on and unlocked. The window takes no focus and never moves the user's mouse: every
pointer event is synthetic. Everything on the GPU is inside ``common.gpu_exclusive()``. Lane numbers are provisional
until the lead's drain.

The case (``MAIN``): ``QMainWindow`` + dock + ``QRenderWidget``, ``fast_gpu.demo_scene`` (10 parts, 2 splitters, every
sag kind), 200k roots traced, the first 20k drawn with their whole tree (about 18 segments per root), fixed-capacity
NaN-gapped line buffer, depth limit 32 (plan 165). A thread stamps pointer moves at ``POINTER_HZ``; the GUI thread
delivers them as real ``QMouseEvent``s to the canvas: rendercanvas event, ``move_part`` + ``set_table``, then compute
and render in one frame.

Clocks
    ``on_submitted_work_done`` is what the plan names, but it raises ``TypeError`` in the pinned wgpu 0.32
    (``params.on_submitted_work_done``). What the plan asks for is how long the GPU really took, not how long the CPU
    took to submit, with no readback in the drag. So:

    - **GPU time (gate)**: ``SubmitClock``. GPU timestamps around every queue submission, resolved and read once after
      the drag, so the drag itself has no read. A frame's time is the sum over its submissions, idle gaps left out. The
      tick is fitted against the wall clock (``timestamp_period_ns``), and a test holds the fit to the driver's value.
    - **Frame interval (gate)**: start of one draw to the start of the next, vsync off, frames only on pointer moves.
      It holds all the user waits for: Qt, rendercanvas, CPU, GPU back-pressure through the swap chain, present.
    - **Fence (cross-check, reported, not held to the limit)**: run ``fence``. ``tracer.wait()`` after each frame, a
      4-byte copy and map, so it is a read and it serializes CPU and GPU: frame start to finished on the wall clock, the
      nearest thing to the plan's clock. It holds the CPU's time to record the frame and the fence's own cost, so it
      is not the GPU's time, and the app does not run that way. It checks the timestamps: the fence must hold the GPU
      time, with no more on top than the CPU's part.

Settings the view layer must keep (each has a run or a control behind it)
    - ``WgpuRenderer(canvas, enable_events=False)``. With pygfx's default every pointer event picks: a blocking
      ``map_sync`` read per event (``renderer.py:982``). Pick on click only.
    - ``QRenderWidget(present_method="screen", max_fps=...)``. The Qt default present is ``bitmap``, a frame download
      per frame, and the default ``max_fps`` is 30. Either alone breaks 60 fps.
    - Frame starts jitter under vsync even when no frame is missed, so that run is judged by fps and missed vblanks.

Negative controls: planted CPU delay (interval gate), the trace submitted three times (the GPU clock sees it, the CPU
clock does not), fence, bitmap and pick events (read counter), planted second private spot (AST count), undersized
buffers (capacity check), unused cells zero instead of NaN (stray lines in the picture), stale line buffer (final-frame
check against CPU f64).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import ctypes
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import common
import numpy as np
import psutil
import pygfx as gfx
import wgpu
from PIL import Image
from proto import fast_gpu as fg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy.spatial import cKDTree

EXP = "E4"

LIMIT_MS = 16.7
"""Plan row 408."""
EVENT_LIMIT_MS = 16.0
"""Plan 345: a Qt event delay above this is an early signal of scenario 3."""
FENCE_OWN_MS = 1.0
"""The fence's own copy, map and poll, allowed on top of the CPU's part in the clock cross-check."""
VSYNC_MISS_LIMIT = 10
"""The p95 of 200 frames in missed refreshes: frame starts jitter under vsync, so p95 of intervals says nothing."""
N_PARTS = 10
N_SPLITTERS = 2
N_ROOTS = 200_000
N_DISPLAY = 20_000
N_FRAMES = 200
MAX_RAYS = 1_200_000
"""Rays per generation: the demo scene needs 4 × 200k, the series worst case of 2 splitters."""
MAX_SEGMENTS = 400_000
"""The demo scene needs about 18 per drawn root."""
WARM_FRAMES = 10
MAX_FPS = 240
"""rendercanvas's default of 30 would cap the drag; this only has to stay above the target."""
WINDOW = (1200, 760)
POINTER_HZ = 250.0
SWEEP_PX = 120.0
SWEEP_S = 1.0
MM_PER_PX = 0.1
"""±12 mm on M_A: its arm walks off the lens and the second splitter, so the tree changes during the drag."""
RAY_SEED = 40
COUNTER_BYTES = len(fg.COUNTER_NAMES) * 4
RAY_COLOR = "#7fff30"
FINAL_TOL_MM = 0.05
FINAL_MAX_FAR_FRACTION = 1e-3
"""AC-26's 99.9 % agreement."""
LA1131_VERTEX_TO_FOCUS_MM = 51.6
"""Thickness 5.3 + back focus 46.3 at 587.6 nm (AGENTS.md); close is enough for the cat's eyes of ``cavity_scene``."""
DEADLINE_S = 80.0
"""The real window stays up about a minute (lane row): the runs left after this are recorded as skipped."""
THIRD_PARTY = ("pygfx", "wgpu", "rendercanvas")
PRIVATE_SCAN_FILES = (Path(__file__), Path(fg.__file__))

CAMERAS = {
    "table": ((300.0, -500.0, 800.0), (300.0, 200.0, 0.0)),
    "close": ((300.0, 100.0, 260.0), (300.0, 200.0, 0.0)),
}
MOVED = {"demo": "M_A", "cavity": "M_E"}


@dataclass(frozen=True)
class Run:
    """One drag in a real window. The defaults are the plan's case; a run changes one thing."""

    name: str
    frames: int = N_FRAMES
    warm: int = WARM_FRAMES
    scene: str = "demo"
    n_roots: int = N_ROOTS
    n_display: int = N_DISPLAY
    max_rays: int = MAX_RAYS
    max_segments: int = MAX_SEGMENTS
    max_depth: int = fg.MAX_DEPTH
    stride: int = 3
    line: str = "line"
    present: str = "screen"
    vsync: bool = False
    window: tuple[int, int] = WINDOW
    camera: str = "table"
    clock: bool = True
    fence: bool = False
    plant_ms: float = 0.0
    trace_repeat: int = 1
    pick_events: bool = False
    triangles_per_part: int = 2000
    shadow: bool = False
    line_path: str = "shared"
    dock_float: bool = False
    save_picture: bool = False
    max_s: float = 25.0


MAIN = Run("main", save_picture=True)
RUNS = (
    MAIN,
    Run("no_markers", clock=False),
    Run("fence", fence=True),
    Run("vsync", vsync=True),
    Run("bitmap_default", present="bitmap", frames=100),
    Run("pick_events_default", pick_events=True, frames=40),
    Run("planted_20ms", plant_ms=20.0, frames=60),
    Run("planted_trace_x3", trace_repeat=3, frames=60),
    Run("cavity", scene="cavity", frames=60),
    Run("cavity_depth16", scene="cavity", max_depth=16, frames=60),
    Run("cavity_800k", scene="cavity", max_rays=800_000, frames=60),
    Run("cavity_800k_depth12", scene="cavity", max_rays=800_000, max_depth=12, frames=60),
    Run("write_buffer_path", line_path="write_buffer", frames=60),
    Run("dock_float", dock_float=True, frames=120),
    Run("roots_50k", n_roots=50_000, frames=100),
    Run("display_2k", n_display=2_000, frames=100),
    Run("display_10k", n_display=10_000, frames=100),
    Run("window_small", window=(640, 420), frames=100),
    Run("window_full", window=(1440, 830), frames=100),
    Run("camera_close", camera="close", frames=100),
    Run("segments", stride=2, line="segment", frames=100),
    Run("thin", stride=2, line="thin", frames=100),
    Run("ac53_preview", triangles_per_part=80_000, shadow=True, frames=100, save_picture=True),
    Run("roots_400k", n_roots=400_000, max_rays=1_800_000, frames=100),
)
"""Plan's case and its controls first: the deadline can only cut the range runs at the end."""
_SMALL = {"frames": 12, "warm": 2, "n_roots": 4_000, "n_display": 400, "max_rays": 20_000, "max_segments": 8_000}
QUICK = (
    Run("main", save_picture=True, **_SMALL),
    Run("fence", fence=True, **_SMALL),
    Run("vsync", vsync=True, **_SMALL),
    Run("bitmap_default", **_SMALL),
    Run("pick_events_default", pick_events=True, **_SMALL),
    Run("planted_20ms", plant_ms=20.0, **_SMALL),
    Run("planted_trace_x3", trace_repeat=3, **_SMALL),
    Run("cavity", scene="cavity", **_SMALL),
    Run("write_buffer_path", line_path="write_buffer", **_SMALL),
    Run("dock_float", dock_float=True, **_SMALL),
)
"""Offscreen smoke test: every code path, no verdict."""
SOAK = Run("soak", frames=2400, clock=False, max_s=35.0)
SOAK_BLOCK_S = 5.0


def percentiles(values: Any) -> dict[str, float] | None:
    """p50, p95, max and mean; ``None`` for no samples."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return None
    p50, p95 = np.percentile(array, [50.0, 95.0])
    return {"p50": float(p50), "p95": float(p95), "max": float(array.max()), "mean": float(array.mean())}


def sweep_px(elapsed_s: float) -> float:
    """Pointer offset from the drag start: a triangle wave, a steady hand. Every frame gets a new position."""
    phase = (elapsed_s / SWEEP_S + 0.25) % 1.0
    return SWEEP_PX * (4.0 * phase - 1.0 if phase < 0.5 else 3.0 - 4.0 * phase)


def missed_vblanks(starts: Any, refresh_hz: float) -> int:
    """Refreshes in the run without a new frame: a missed frame, once the jitter of present times averages out."""
    array = np.asarray(starts, dtype=float)
    if array.size < 2:
        return 0
    return max(0, round((array[-1] - array[0]) * refresh_hz) - (array.size - 1))


# ---- what must be measured about the code ---------------------------------------


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def private_api_spots(source: str) -> list[str]:
    """Functions reaching into another object's private name, or importing one from pygfx, wgpu or rendercanvas.

    ``self._x`` is the object's own business and does not count. The answer is a list of spots, not of accesses: the
    plan's limit is about how many places must change when pygfx does.
    """
    spots: set[str] = set()

    def visit(node: ast.AST, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = where
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                inner = f"{where}.{child.name}" if where else child.name
            if isinstance(child, ast.Attribute) and _private(child.attr):
                if not (isinstance(child.value, ast.Name) and child.value.id in ("self", "cls")):
                    spots.add(inner or "<module>")
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    parts = alias.name.split(".")
                    if parts[0] in THIRD_PARTY and any(_private(p) for p in parts):
                        spots.add(inner or "<module>")
            elif isinstance(child, ast.ImportFrom) and child.module:
                parts = child.module.split(".")
                names = [alias.name for alias in child.names]
                if parts[0] in THIRD_PARTY and any(_private(p) for p in [*parts, *names]):
                    spots.add(inner or "<module>")
            visit(child, inner)

    visit(ast.parse(source), "")
    return sorted(spots)


def scan_private_spots() -> dict[str, list[str]]:
    """The private spots of the view code and of the tracer it uses."""
    return {path.name: private_api_spots(path.read_text(encoding="utf-8")) for path in PRIVATE_SCAN_FILES}


class ReadWatch:
    """Counts buffer mappings, the only way data gets from the GPU to the CPU, per phase of a run.

    ``queue.read_buffer``, ``queue.read_texture``, ``map_sync`` and the bitmap present all end in ``map_async``.
    """

    def __init__(self, device: Any) -> None:
        self.phase = ""
        self.calls: Counter[tuple[str, str, str]] = Counter()
        self._type = type(device.create_buffer(size=4, usage=wgpu.BufferUsage.COPY_DST))
        self._original = self._type.map_async

    def __enter__(self) -> ReadWatch:
        original = self._original

        def map_async(buffer: Any, mode: Any, *args: Any, **kwargs: Any) -> Any:
            if self.phase:
                self.calls[(self.phase, buffer.label or "", str(mode))] += 1
            return original(buffer, mode, *args, **kwargs)

        self._type.map_async = map_async
        return self

    def __exit__(self, *_: object) -> None:
        self._type.map_async = self._original

    def count(self, phase: str, *, exclude_label: str | None = None) -> int:
        return sum(n for (p, label, _), n in self.calls.items() if p == phase and label != exclude_label)

    def table(self, phase: str) -> dict[str, int]:
        return {f"{label or '(이름 없음)'} / {mode}": n for (p, label, mode), n in self.calls.items() if p == phase}


class SubmitClock:
    """GPU timestamps around every queue submission; nothing is read before ``read`` after the drag.

    A submission becomes [marker, its command buffers, marker]. A marker is an empty compute pass whose timestamp the
    GPU writes when all earlier work is done, so end - begin is that submission's own execution and idle gaps between
    submissions do not count. pygfx's own submissions (render, flush) are caught the same way, with no change to pygfx.
    """

    QUERIES = 4096

    def __init__(self, device: Any) -> None:
        self.device = device
        self.query_set = device.create_query_set(type="timestamp", count=self.QUERIES)
        self._resolved = device.create_buffer(
            size=self.QUERIES * 8, usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC
        )
        self._type = type(device.queue)
        self._original = self._type.submit
        self.recording = False
        self.frame = 0
        self.spans: list[tuple[int, int]] = []
        self._used = 0

    def marker(self, **writes: int) -> Any:
        encoder = self.device.create_command_encoder()
        encoder.begin_compute_pass(timestamp_writes={"query_set": self.query_set, **writes}).end()
        return encoder.finish()

    def __enter__(self) -> SubmitClock:
        original = self._original

        def submit(queue: Any, command_buffers: Any) -> Any:
            if self.recording and self._used + 2 <= self.QUERIES:
                first = self._used
                self._used += 2
                self.spans.append((self.frame, first))
                command_buffers = [
                    self.marker(beginning_of_pass_write_index=first),
                    *command_buffers,
                    self.marker(end_of_pass_write_index=first + 1),
                ]
            return original(queue, command_buffers)

        self._type.submit = submit
        return self

    def __exit__(self, *_: object) -> None:
        self._type.submit = self._original

    def read(self) -> np.ndarray:
        """All timestamps written, in ticks. A blocking read: after the drag only."""
        encoder = self.device.create_command_encoder()
        encoder.resolve_query_set(self.query_set, 0, self._used, self._resolved, 0)
        self.device.queue.submit([encoder.finish()])
        raw = self.device.queue.read_buffer(self._resolved, 0, self._used * 8)
        return np.frombuffer(raw, dtype=np.uint64).astype(np.float64)

    def frame_ms(self, period_ns: float) -> dict[int, list[float]]:
        """{frame: duration of each submission of it, ms}, in submission order."""
        stamps = self.read() if self._used else np.zeros(0)
        out: dict[int, list[float]] = {}
        for frame, first in self.spans:
            out.setdefault(frame, []).append((stamps[first + 1] - stamps[first]) * period_ns * 1e-6)
        return out


def timestamp_period_ns(device: Any, *, stamps: int = 120, gap_s: float = 0.004, skip: int = 10) -> dict[str, float]:
    """ns per GPU tick: a fit of the wall clock against timestamps. The first ones lag by tens of ms: skipped.

    wgpu-py exposes no timestamp period, and resolved timestamps are raw ticks on Vulkan.
    """
    query_set = device.create_query_set(type="timestamp", count=stamps)
    resolved = device.create_buffer(size=stamps * 8, usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
    fence = device.create_buffer(size=4, usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
    walls = np.zeros(stamps)
    for i in range(stamps):
        encoder = device.create_command_encoder()
        encoder.begin_compute_pass(timestamp_writes={"query_set": query_set, "beginning_of_pass_write_index": i}).end()
        device.queue.submit([encoder.finish()])
        device.queue.read_buffer(fence, 0, 4)
        walls[i] = time.perf_counter()
        time.sleep(gap_s)
    encoder = device.create_command_encoder()
    encoder.resolve_query_set(query_set, 0, stamps, resolved, 0)
    device.queue.submit([encoder.finish()])
    ticks = np.frombuffer(device.queue.read_buffer(resolved), dtype=np.uint64).astype(np.float64)[skip:]
    wall = walls[skip:]
    keep = np.ones(ticks.size, dtype=bool)
    for _ in range(3):  # a busy CPU delays a fence now and then: drop what lies off the line
        slope, intercept = np.polyfit(ticks[keep] - ticks[0], wall[keep] - wall[0], 1)
        residual = wall - wall[0] - slope * (ticks - ticks[0]) - intercept
        keep = np.abs(residual) <= max(3.0 * residual[keep].std(), 1e-4)
    return {
        "period_ns": float(slope * 1e9),
        "span_s": float(wall[-1] - wall[0]),
        "residual_rms_ms": float(residual[keep].std() * 1e3),
        "n_used": int(keep.sum()),
        "n_stamps": int(stamps),
    }


# ---- the view -----------------------------------------------------------------


class ViewTracer(fg.FastTracer):
    """The prototype tracer plus a copy of its counters into a history buffer: per-frame numbers with no read."""

    def copy_counters(self, encoder: Any, history: Any, frame: int) -> None:
        encoder.copy_buffer_to_buffer(self._counters, 0, history, frame * COUNTER_BYTES, COUNTER_BYTES)


def shared_line_buffer(tracer: fg.FastTracer) -> gfx.Buffer:
    """pygfx draws the tracer's line buffer directly: the view layer's one private API spot."""
    buffer = gfx.Buffer(nbytes=tracer.segment_bytes, nitems=tracer.segment_vertices, format="3xf4")
    buffer._wgpu_object = tracer.segment_buffer
    buffer._wgpu_usage = int(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC)
    return buffer


def view_device() -> Any:
    """The pygfx device, with timestamps when it can still be asked for; a test session may have created it already."""
    try:
        gfx.renderers.wgpu.enable_wgpu_features("timestamp-query")
    except RuntimeError:
        pass
    return gfx.renderers.wgpu.get_shared().device


def cavity_scene(wl_um: float = 0.5876) -> fg.FastTable:
    """10 parts, 2 splitters, no way out: the recirculating worst case of 2 splitters, for ``cavity_rays``.

    Every port of both splitters leads back to a splitter: directly (BS1 to BS2), by a mirror at normal incidence, or
    by a cat's eye (lens + mirror at its focus, so the beam comes back collimated). In series 2 splitters give 4 rays
    per root per generation; here each hit doubles until the power, depth or buffer limits stop it.
    """
    b = fg.TableBuilder()
    gap, leg, radius = 120.0, 100.0, 19.0
    normal = (1.0, -1.0, 0.0)
    focus = 30.0 + LA1131_VERTEX_TO_FOCUS_MM
    b.splitter("BS1", (0.0, 0.0, 0.0), normal, radius)
    b.splitter("BS2", (gap, 0.0, 0.0), normal, radius)
    b.mirror("M_W", (-80.0, 0.0, 0.0), (1.0, 0.0, 0.0), radius)
    b.mirror("M_S", (0.0, -leg, 0.0), (0.0, 1.0, 0.0), radius)
    b.mirror("M_N", (gap, leg, 0.0), (0.0, -1.0, 0.0), radius)
    b.mirror("M_E", (gap + leg, 0.0, 0.0), (-1.0, 0.0, 0.0), radius)
    b.zmx("L1", "LA1131.zmx", (0.0, 30.0, 0.0), (0.0, 1.0, 0.0), wl_um=wl_um)
    b.mirror("M_L1", (0.0, focus, 0.0), (0.0, -1.0, 0.0), radius)
    b.zmx("L2", "LA1131.zmx", (gap, -30.0, 0.0), (0.0, -1.0, 0.0), wl_um=wl_um)
    b.mirror("M_L2", (gap, -focus, 0.0), (0.0, 1.0, 0.0), radius)
    return b.build()


def cavity_rays(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rays for ``cavity_scene``: the beam of ``demo_rays``, starting between M_W and BS1."""
    return fg.fan_rays((-40.0, 0.0, 0.0), (1.0, 0.0, 0.0), n, radius=6.0, theta=2e-3, back_mm=20.0, seed=seed)


def count_parts(table: fg.FastTable) -> tuple[int, int]:
    """(parts, splitters) of a table, counted from the table itself."""
    parts = {row.part for row in table.rows}
    splitters = {row.part for row in table.rows if row.interaction == fg.INT_SPLIT}
    return len(parts), len(splitters)


def _part_mesh(table: fg.FastTable, part: int, triangles: int) -> tuple[gfx.Mesh, np.ndarray]:
    """A disc for one part, along the axis of its first surface, of about ``triangles`` triangles; and its centre."""
    rows = [row for row in table.rows if row.part == part]
    centre = np.mean([row.origin for row in rows], axis=0)
    axis = rows[0].rotation[:, 2]
    along = [float(np.dot(row.origin - centre, axis)) for row in rows]
    height = max(along) - min(along) + 3.0
    radius = max(max(abs(row.extent[1]), abs(row.extent[2])) for row in rows)
    radial = max(16, round(math.sqrt(triangles)))
    geometry = gfx.cylinder_geometry(radius, radius, height, radial, max(1, radial // 2))
    mesh = gfx.Mesh(geometry, gfx.MeshStandardMaterial(color="#9aa4b2", roughness=0.4, metalness=0.2))
    matrix = np.eye(4)
    matrix[:3, :3] = rows[0].rotation
    matrix[:3, 3] = centre
    mesh.local.matrix = matrix
    return mesh, centre


def _line_object(buffer: gfx.Buffer, line: str) -> gfx.Line:
    material = {
        "line": lambda: gfx.LineMaterial(thickness=1.0, color=RAY_COLOR),
        "segment": lambda: gfx.LineSegmentMaterial(thickness=1.0, color=RAY_COLOR),
        "thin": lambda: gfx.LineThinSegmentMaterial(color=RAY_COLOR),
    }[line]()
    return gfx.Line(gfx.Geometry(positions=buffer), material)


@dataclass
class View:
    """The pygfx side of a run."""

    scene: gfx.Scene
    camera: gfx.PerspectiveCamera
    meshes: dict[int, gfx.Mesh]
    centres: dict[int, np.ndarray]
    triangles: int


def build_view(table: fg.FastTable, buffer: gfx.Buffer, run: Run) -> View:
    """The 3D view of the bench: table, lights, one mesh per part, and the shared line buffer."""
    scene = gfx.Scene()
    scene.add(gfx.Background.from_color("#10141a"))
    scene.add(gfx.AmbientLight(intensity=0.5))
    sun = gfx.DirectionalLight(intensity=2.0)
    sun.local.position = (400.0, 50.0, 300.0)  # the default shadow box is ±500 mm around the light
    sun.target.local.position = (300.0, 200.0, -40.0)
    scene.add(sun, sun.target)
    floor = gfx.Mesh(gfx.box_geometry(1600.0, 1600.0, 4.0), gfx.MeshStandardMaterial(color="#333a44"))
    floor.local.position = (300.0, 200.0, -40.0)
    scene.add(floor)
    if run.shadow:
        sun.cast_shadow = True
        floor.receive_shadow = True
    meshes, centres, triangles = {}, {}, 0
    for part in sorted({row.part for row in table.rows}):
        mesh, centre = _part_mesh(table, part, run.triangles_per_part)
        mesh.cast_shadow = run.shadow
        scene.add(mesh)
        meshes[part], centres[part] = mesh, centre
        triangles += len(mesh.geometry.indices.data)
    scene.add(_line_object(buffer, run.line))
    camera = gfx.PerspectiveCamera(50.0)
    camera.world.reference_up = (0.0, 0.0, 1.0)
    eye, target = CAMERAS[run.camera]
    camera.local.position = eye
    camera.look_at(target)
    return View(scene, camera, meshes, centres, triangles)


def qt_app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(["optray-e4"])


def spin(ms: int) -> None:
    """Run the Qt event loop for ``ms``."""
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(ms, loop.quit)
    loop.exec()


class BenchWindow:
    """``QMainWindow`` with the 3D view in a dock, one window for all the runs. It takes no focus from the user."""

    def __init__(self) -> None:
        qt_app()
        from rendercanvas.pyside6 import QRenderWidget  # after the QApplication, as in the real GUI

        self._widget_type = QRenderWidget
        self.win = QtWidgets.QMainWindow()
        self.win.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.win.setWindowFlags(
            self.win.windowFlags()
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.win.setWindowTitle("optray E4 측정: 약 1분 뒤 저절로 닫힙니다")
        label = QtWidgets.QLabel("E4")
        label.setMaximumWidth(60)
        self.win.setCentralWidget(label)
        self.dock = QtWidgets.QDockWidget("3D 뷰", self.win)
        self.win.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.canvas: Any = None

    def new_canvas(self, run: Run) -> Any:
        self.close_canvas()
        self.canvas = self._widget_type(
            self.dock, update_mode="ondemand", max_fps=MAX_FPS, vsync=run.vsync, present_method=run.present
        )
        self.dock.setWidget(self.canvas)
        self.win.resize(*run.window)
        self.win.show()
        self.canvas.show()
        spin(30)
        return self.canvas

    def close_canvas(self) -> None:
        if self.canvas is not None:
            spin(60)  # pending present of the bitmap path, queued pointer events
            self.canvas.close()
            self.canvas = None
            spin(30)

    def close(self) -> None:
        self.close_canvas()
        self.win.close()
        spin(30)

    def refresh_hz(self) -> float:
        screen = self.win.screen()
        return float(screen.refreshRate()) if screen is not None else 60.0

    def holds_foreground(self) -> bool:
        """The window has the user's keyboard. Windows' own answer: Qt's ``isActiveWindow`` is true without it."""
        if sys.platform != "win32":
            return self.win.isActiveWindow()
        return ctypes.windll.user32.GetForegroundWindow() == int(self.win.winId())

    def screen_info(self) -> dict[str, Any]:
        screen = self.win.screen()
        if screen is None:
            return {}
        return {
            "name": screen.name(),
            "size": list(screen.size().toTuple()),
            "device_pixel_ratio": float(screen.devicePixelRatio()),
            "refresh_hz": float(screen.refreshRate()),
            "window_visible": self.win.isVisible(),
            "took_foreground": self.holds_foreground(),
        }


class PointerFeed(QtCore.QObject):
    """A mouse: a thread stamps moves at ``POINTER_HZ``, the GUI thread delivers them to the canvas as ``QMouseEvent``s.

    The stamp to delivery is the Qt event delay of plan 345: how long a posted event waits for the GUI thread.
    """

    tick = QtCore.Signal(float)

    def __init__(self, canvas: Any) -> None:
        super().__init__()
        self.canvas = canvas
        self.recording = False
        self.latency_ms: list[float] = []
        self.oldest: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._centre = QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0)
        self._start = time.perf_counter()
        self.tick.connect(self._deliver, QtCore.Qt.ConnectionType.QueuedConnection)

    def _pump(self) -> None:
        period = 1.0 / POINTER_HZ
        while not self._stop.is_set():
            self.tick.emit(time.perf_counter())
            time.sleep(period)

    def _send(self, kind: Any, position: QtCore.QPointF, button: Any, buttons: Any) -> None:
        modifier = QtCore.Qt.KeyboardModifier.NoModifier
        event = QtGui.QMouseEvent(kind, position, position, button, buttons, modifier)
        QtWidgets.QApplication.sendEvent(self.canvas, event)

    def _deliver(self, stamped: float) -> None:
        if self._stop.is_set():
            return
        now = time.perf_counter()
        if self.recording:
            self.latency_ms.append((now - stamped) * 1e3)
        if self.oldest is None:
            self.oldest = stamped
        position = self._centre + QtCore.QPointF(sweep_px(now - self._start), 0.0)
        left = QtCore.Qt.MouseButton.LeftButton
        self._send(QtCore.QEvent.Type.MouseMove, position, QtCore.Qt.MouseButton.NoButton, left)

    def start(self) -> None:
        self._start = time.perf_counter()
        left = QtCore.Qt.MouseButton.LeftButton
        self._send(QtCore.QEvent.Type.MouseButtonPress, self._centre, left, left)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        no_button = QtCore.Qt.MouseButton.NoButton
        left = QtCore.Qt.MouseButton.LeftButton
        self._send(QtCore.QEvent.Type.MouseButtonRelease, self._centre, left, no_button)


@dataclass
class FrameLog:
    """Clocks of each frame, seconds on ``perf_counter`` or ms where named."""

    starts: list[float] = field(default_factory=list)
    traced: list[float] = field(default_factory=list)
    rendered: list[float] = field(default_factory=list)
    finished: list[float] = field(default_factory=list)
    new_table: list[bool] = field(default_factory=list)
    input_ms: list[float] = field(default_factory=list)
    handler_ms: list[float] = field(default_factory=list)


@dataclass
class Bench:
    """What the runs share: the device, the scenes and their rays, the current tracer with its line buffer."""

    device: Any
    period_ns: float
    tracer: ViewTracer | None = None
    line_buffer: gfx.Buffer | None = None
    _key: tuple[int, int, int, int] | None = None
    _scenes: dict[str, tuple[fg.FastTable, int]] = field(default_factory=dict)
    _rays: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def scene(self, name: str) -> tuple[fg.FastTable, int]:
        if name not in self._scenes:
            table = fg.demo_scene() if name == "demo" else cavity_scene()
            self._scenes[name] = (table, table.rows[table.index(MOVED[name])].part)
        return self._scenes[name]

    def rays(self, scene: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        if (scene, n) not in self._rays:
            make = fg.demo_rays if scene == "demo" else cavity_rays
            self._rays[(scene, n)] = make(n, seed=RAY_SEED)
        return self._rays[(scene, n)]

    def tracer_for(self, run: Run) -> tuple[ViewTracer, gfx.Buffer]:
        key = (run.max_rays, run.max_segments, run.max_depth, run.stride)
        if key != self._key or self.tracer is None or self.line_buffer is None:
            self.tracer, self.line_buffer = None, None  # release the old buffers first
            self.tracer = ViewTracer(
                self.device,
                max_rays=run.max_rays,
                max_segments=run.max_segments,
                max_depth=run.max_depth,
                segment_stride=run.stride,
            )
            self.line_buffer = shared_line_buffer(self.tracer)
            self._key = key
        return self.tracer, self.line_buffer


def _counter_summary(history: np.ndarray, n_roots: int) -> dict[str, Any]:
    """Worst values over the frames of a run, from the per-frame counters."""
    names = list(fg.COUNTER_NAMES)
    column = {name: history[:, i] for i, name in enumerate(names)}
    if len(history) == 0:
        return {}
    worst = {name: int(column[name].max()) for name in names if name not in ("out_count", "event_count")}
    worst["seg_count_min"] = int(column["seg_count"].min())
    worst["rays_traced_max"] = int(column["total_rays"].max()) + n_roots
    worst["max_generation_over_roots"] = worst["max_generation"] / max(n_roots, 1)
    return worst


def _gpu_summary(spans: dict[int, list[float]], frames: range, n_trace: int) -> dict[str, Any]:
    """Per-frame GPU times of a run: the first ``n_trace`` submissions of a frame are the trace, the rest the render."""
    trace, render = [], []
    for frame in frames:
        durations = spans.get(frame)
        if durations:
            trace.append(sum(durations[:n_trace]))
            render.append(sum(durations[n_trace:]))
    busy = [a + b for a, b in zip(trace, render, strict=True)]
    return {"trace": trace, "render": render, "busy": busy}


def save_picture(name: str, renderer: gfx.renderers.WgpuRenderer) -> str:
    """The last frame as a PNG outside the repo, for a person to look at."""
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "optray" / "bench_p0" / "e4"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}.png"
    Image.fromarray(np.asarray(renderer.snapshot())[..., :3]).save(target)
    return target.as_posix()


def run_drag(run: Run, bench: Bench, window: BenchWindow, *, keep_final: bool = False) -> dict[str, Any]:
    """One drag of ``run.frames`` frames in a real canvas. Returns the summary; raw arrays under ``samples``."""
    device = bench.device
    table, part = bench.scene(run.scene)
    arrays = table.arrays()
    pos, direction = bench.rays(run.scene, run.n_roots)
    tracer, line_buffer = bench.tracer_for(run)
    tracer.set_table(arrays)
    tracer.set_rays(pos, direction, n_display=run.n_display)
    if run.line_path == "write_buffer":  # the plan's fallback: pygfx owns the buffer, the tracer's output is read back
        line_buffer = gfx.Buffer(np.full((tracer.segment_vertices, 3), np.nan, dtype=np.float32))

    canvas = window.new_canvas(run)
    renderer = gfx.renderers.WgpuRenderer(canvas, enable_events=run.pick_events)
    view = build_view(table, line_buffer, run)
    mesh = view.meshes[part]
    mesh_start = view.centres[part].copy()

    total_frames = run.warm + run.frames + 1
    history = device.create_buffer(
        size=total_frames * COUNTER_BYTES, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
    )
    log = FrameLog()
    feed = PointerFeed(canvas)
    loop = QtCore.QEventLoop()
    clock = SubmitClock(device) if run.clock and "timestamp-query" in device.features else None
    watch = ReadWatch(device)
    win_id = int(canvas.winId())
    last_x: list[float | None] = [None]
    offset = [0.0]
    drawn_offset = [0.0]
    moved = [False]
    pending_input: list[float | None] = [None]
    handler_ms = [0.0]
    finished = [False]

    def on_pointer_move(event: dict[str, Any]) -> None:
        start = time.perf_counter()
        if 1 not in event.get("buttons", ()):
            return
        x = float(event["x"])
        if last_x[0] is not None and x != last_x[0]:
            delta = (x - last_x[0]) * MM_PER_PX
            fg.move_part(arrays, part, (delta, 0.0, 0.0))
            tracer.set_table(arrays)
            offset[0] += delta
            mesh.local.position = (mesh_start[0] + offset[0], mesh_start[1], mesh_start[2])
            moved[0] = True
            pending_input[0], feed.oldest = feed.oldest, None
        last_x[0] = x
        handler_ms[0] += (time.perf_counter() - start) * 1e3
        canvas.request_draw()

    def draw() -> None:
        index = len(log.starts)
        recording = run.warm <= index and not finished[0]
        watch.phase = "drag" if recording else ("warm" if not finished[0] else "")
        feed.recording = recording
        if clock is not None:
            clock.recording = recording
            clock.frame = index
        start = time.perf_counter()
        for repeat in range(
            run.trace_repeat
        ):  # one submission each: encode's indirect arguments are written per submit
            encoder = device.create_command_encoder()
            tracer.encode(encoder)
            if index < total_frames and repeat == run.trace_repeat - 1:
                tracer.copy_counters(encoder, history, index)
            device.queue.submit([encoder.finish()])
        if run.line_path == "write_buffer":
            raw = device.queue.read_buffer(tracer.segment_buffer)
            line_buffer.data[:] = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)
            line_buffer.update_full()
        traced = time.perf_counter()
        renderer.render(view.scene, view.camera)
        rendered = time.perf_counter()
        if run.fence:
            tracer.wait()
        if run.plant_ms:
            end = rendered + run.plant_ms * 1e-3
            while time.perf_counter() < end:
                pass
        done = time.perf_counter()
        if finished[0]:
            return
        log.starts.append(start)
        log.traced.append(traced)
        log.rendered.append(rendered)
        log.finished.append(done)
        log.new_table.append(moved[0])
        log.handler_ms.append(handler_ms[0])
        if pending_input[0] is not None:
            log.input_ms.append((rendered - pending_input[0]) * 1e3)
        moved[0], pending_input[0], handler_ms[0] = False, None, 0.0
        drawn_offset[0] = offset[0]
        if run.dock_float and index in (run.warm + run.frames // 3, run.warm + 2 * run.frames // 3):
            floating = index == run.warm + run.frames // 3
            QtCore.QTimer.singleShot(0, lambda: window.dock.setFloating(floating))
        if index + 1 >= total_frames:
            finished[0] = True
            watch.phase = ""
            feed.recording = False
            if clock is not None:
                clock.recording = False
            QtCore.QTimer.singleShot(0, loop.quit)

    canvas.request_draw(draw)
    canvas.add_event_handler(on_pointer_move, "pointer_move")
    watchdog = QtCore.QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(loop.quit)
    watchdog.start(int(run.max_s * 1000))
    with watch, clock if clock is not None else contextlib.nullcontext():
        feed.start()
        loop.exec()
        finished[0] = True
        watch.phase = ""
        feed.recording = False
        if clock is not None:
            clock.recording = False
        feed.stop()
        watchdog.stop()
        spans = clock.frame_ms(bench.period_ns) if clock is not None else {}
    canvas.remove_event_handler(on_pointer_move, "pointer_move")

    got = len(log.starts)
    measured = range(run.warm, min(got, run.warm + run.frames))
    starts = np.array(log.starts, dtype=float)
    traced = np.array(log.traced, dtype=float)
    rendered = np.array(log.rendered, dtype=float)
    done_at = np.array(log.finished, dtype=float)
    window_starts = starts[run.warm : run.warm + run.frames + 1]
    intervals = np.diff(window_starts) * 1e3
    pick = np.array(list(measured), dtype=int)
    raw_history = np.frombuffer(device.queue.read_buffer(history), dtype=np.uint32).reshape(total_frames, -1)
    gpu = _gpu_summary(spans, measured, run.trace_repeat)
    elapsed = float(window_starts[-1] - window_starts[0]) if window_starts.size > 1 else 0.0
    refresh = window.refresh_hz()
    out: dict[str, Any] = {
        "name": run.name,
        "frames": int(intervals.size),
        "frames_asked": run.frames,
        "n_roots": run.n_roots,
        "n_display": run.n_display,
        "max_rays": run.max_rays,
        "max_segments": run.max_segments,
        "max_depth": run.max_depth,
        "line": run.line,
        "stride": run.stride,
        "present": run.present,
        "vsync": run.vsync,
        "triangles": view.triangles,
        "shadow": run.shadow,
        "physical_size": list(canvas.get_physical_size()),
        "pixel_ratio": float(canvas.get_pixel_ratio()),
        "pixel_scale": float(renderer.pixel_scale),
        "ppaa": str(renderer.ppaa),
        "first_frame_ms": float((done_at[0] - starts[0]) * 1e3) if got else None,
        "interval_ms": percentiles(intervals),
        "fps": float(intervals.size / elapsed) if elapsed > 0.0 else 0.0,
        "missed_vblanks": missed_vblanks(window_starts, refresh),
        "trace_submit_cpu_ms": percentiles((traced[pick] - starts[pick]) * 1e3) if pick.size else None,
        "render_cpu_ms": percentiles((rendered[pick] - traced[pick]) * 1e3) if pick.size else None,
        "draw_cpu_ms": percentiles((done_at[pick] - starts[pick]) * 1e3) if pick.size else None,
        "fence_ms": percentiles((done_at[pick] - starts[pick]) * 1e3) if run.fence and pick.size else None,
        "handler_ms": percentiles(np.array(log.handler_ms)[pick]) if pick.size else None,
        "event_latency_ms": percentiles(feed.latency_ms),
        "input_to_rendered_ms": percentiles(log.input_ms[run.warm :]),
        "gpu_trace_ms": percentiles(gpu["trace"]),
        "gpu_render_ms": percentiles(gpu["render"]),
        "gpu_busy_ms": percentiles(gpu["busy"]),
        "submissions_per_frame": float(np.mean([len(v) for v in spans.values()])) if spans else None,
        "reads": watch.count("drag"),
        "reads_outside_present": watch.count("drag", exclude_label="copy-buffer"),
        "reads_by_buffer": watch.table("drag"),
        "reads_warm": watch.count("warm"),
        "new_table_frames": int(np.count_nonzero(np.array(log.new_table)[pick])) if pick.size else 0,
        "counters": _counter_summary(raw_history[pick], run.n_roots) if pick.size else {},
        "timed_out": got < total_frames,
        "win_id_changed": int(canvas.winId()) != win_id,
    }
    out["samples"] = {
        "intervals_ms": intervals,
        "gpu_trace_ms": np.array(gpu["trace"]),
        "gpu_render_ms": np.array(gpu["render"]),
        "gpu_busy_ms": np.array(gpu["busy"]),
        "seg_count": raw_history[pick, list(fg.COUNTER_NAMES).index("seg_count")] if pick.size else np.zeros(0),
    }
    if run.save_picture:
        out["picture"] = save_picture(run.name, renderer)
    if keep_final:
        out["final"] = {
            "offset_mm": drawn_offset[0],
            "segments": tracer.read_segments(),
            "snapshot": np.asarray(renderer.snapshot()).copy(),
            "counters": tracer.read_counters(),
            "part": part,
        }
    window.close_canvas()
    return out


# ---- what the drawn frame must agree with ---------------------------------------


def moved_table(table: fg.FastTable, part: int, delta_x_mm: float) -> fg.FastTable:
    """The CPU's table after ``move_part`` of ``delta_x_mm`` along x."""
    shift = np.array([delta_x_mm, 0.0, 0.0])
    rows = [replace(row, origin=row.origin + shift) if row.part == part else row for row in table.rows]
    pick = np.array([row.part == part for row in table.rows])
    bound, part_bound = table.bound.copy(), table.part_bound.copy()
    bound[pick, :3] += shift
    part_bound[pick, :3] += shift
    return fg.FastTable(rows, bound, part_bound)


def generation_sizes(cpu: fg.CpuTrace, n_roots: int) -> list[int]:
    """Rays per generation: the roots, then the events that hand on to a child."""
    code = np.asarray(cpu.code, np.uint32)
    variant = code & 3
    stopped = (code >= fg.CODE_ESCAPE) | (variant == fg.V_ABSORB) | (variant == fg.V_STOPPED)
    return [n_roots, *np.bincount(np.asarray(cpu.depth)[~stopped]).tolist()]


def final_frame_check(
    segments: np.ndarray, table: fg.FastTable, pos: np.ndarray, direction: np.ndarray, *, max_depth: int
) -> dict[str, Any]:
    """The line buffer against CPU f64 on the same table: segment ends are the events, both ways, and as many."""
    cpu = fg.cpu_trace(table, pos, direction, max_depth=max_depth)
    used = np.isfinite(segments[:, 0, 0])
    ends = segments[used, 1].astype(np.float64)
    events = cpu.pos
    gpu_to_cpu = cKDTree(events).query(ends)[0]
    cpu_to_gpu = cKDTree(ends).query(events)[0]
    return {
        "n_gpu_segments": int(used.sum()),
        "n_cpu_segments": int(cpu.counters["rays_traced"]),
        "segment_count_error": abs(int(used.sum()) - int(cpu.counters["rays_traced"]))
        / max(int(cpu.counters["rays_traced"]), 1),
        "far_fraction": float(max(np.mean(gpu_to_cpu > FINAL_TOL_MM), np.mean(cpu_to_gpu > FINAL_TOL_MM))),
        "max_distance_mm": float(max(gpu_to_cpu.max(), cpu_to_gpu.max())),
        "p999_distance_mm": float(max(np.percentile(gpu_to_cpu, 99.9), np.percentile(cpu_to_gpu, 99.9))),
        "generation_sizes": generation_sizes(cpu, len(pos)),
        "unused_cells_nan": bool(np.isnan(segments[~used]).all()),
        "separators_nan": bool(segments.shape[1] < 3 or np.isnan(segments[:, 2]).all()),
    }


def ray_pixels(image: np.ndarray) -> int:
    """Pixels of the rays' colour: green well above red and blue, nothing else in the view is."""
    rgb = np.asarray(image, dtype=np.int32)[..., :3]
    return int(np.count_nonzero((rgb[..., 1] > 180) & (rgb[..., 1] - rgb[..., 2] > 100)))


def capacity_ok(summary: dict[str, Any]) -> bool:
    """No segment and no ray beyond what the buffers hold, in any frame."""
    counters = summary["counters"]
    return counters["seg_count"] <= summary["max_segments"] and counters["ray_overflow"] == 0


# ---- controls with no window -----------------------------------------------------


def line_picture(
    device: Any, table: fg.FastTable, rays: tuple[np.ndarray, np.ndarray], *, zero_gap: bool
) -> np.ndarray:
    """Lit pixels of a small offscreen drawing of the line buffer; ``zero_gap`` plants 0.0 in place of the NaN bits."""
    sources = None
    if zero_gap:
        source = (fg.SHADER_DIR / "control.wgsl").read_text(encoding="utf-8")
        if "0x7FC00000u" not in source:
            raise ValueError("control.wgsl has no NaN constant to plant over")
        sources = {"control": source.replace("0x7FC00000u", "0x00000000u")}
    tracer = ViewTracer(device, max_rays=4096, max_segments=2000, max_depth=16, sources=sources)
    tracer.set_table(table)
    tracer.set_rays(*rays, n_display=len(rays[0]))
    target = gfx.Texture(dim=2, size=(640, 400, 1), format="rgba8unorm")
    renderer = gfx.renderers.WgpuRenderer(target, enable_events=False)
    scene = gfx.Scene()
    scene.add(gfx.Background.from_color("#000"))
    scene.add(_line_object(shared_line_buffer(tracer), "line"))
    camera = gfx.PerspectiveCamera(50.0)
    camera.world.reference_up = (0.0, 0.0, 1.0)
    eye, at = CAMERAS["table"]
    camera.local.position = eye
    camera.look_at(at)
    camera.set_view_size(640, 400)
    tracer.run()
    renderer.render(scene, camera)
    return np.asarray(renderer.snapshot())[..., :3].sum(axis=2) > 0


def zero_gap_control(bench: Bench) -> dict[str, Any]:
    """NaN gaps draw no stray lines; zeros in their place connect every segment through the origin."""
    table, _ = bench.scene("demo")
    rays = bench.rays("demo", 4_000)
    rays = (rays[0][:40], rays[1][:40])
    nan_a = line_picture(bench.device, table, rays, zero_gap=False)
    nan_b = line_picture(bench.device, table, rays, zero_gap=False)
    zero = line_picture(bench.device, table, rays, zero_gap=True)
    return {
        "lit_nan": int(nan_a.sum()),
        "repeat_changed": int(np.count_nonzero(nan_a != nan_b)),
        "extra_with_zero": int(np.count_nonzero(zero & ~nan_a)),
    }


def capacity_control(bench: Bench) -> dict[str, Any]:
    """Buffers too small for the plan's case must show in the counters, not as a silently cut picture."""
    table, _ = bench.scene("demo")
    pos, direction = bench.rays("demo", N_ROOTS)
    tracer = ViewTracer(bench.device, max_rays=400_000, max_segments=100_000, max_depth=fg.MAX_DEPTH)
    tracer.set_table(table)
    tracer.set_rays(pos, direction, n_display=N_DISPLAY)
    tracer.run()
    counters = tracer.read_counters()
    return {
        "seg_count": counters["seg_count"],
        "max_segments": 100_000,
        "ray_overflow": counters["ray_overflow"],
        "max_generation": counters["max_generation"],
        "caught": not capacity_ok({"counters": counters, "max_segments": 100_000}),
    }


def plan_clock_state(device: Any) -> str:
    """What the plan's clock does in this wgpu right now."""
    try:
        device.queue.on_submitted_work_done_sync()
    except Exception as exc:  # what it raises is the finding
        return f"{type(exc).__name__}: {exc}"
    return "동작함"


# ---- the experiment --------------------------------------------------------------


def _strip(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key not in ("samples", "final")}


def build_criteria(
    main: dict[str, Any],
    fence: dict[str, Any] | None,
    vsync: dict[str, Any] | None,
    spots: dict[str, list[str]],
    table: fg.FastTable,
    final: dict[str, Any],
    pixels: int,
) -> list[common.Criterion]:
    """The plan row, measured on the main run; every value from this run."""
    n_parts, n_splitters = count_parts(table)
    counters = main["counters"]
    n_spots = sum(len(v) for v in spots.values())
    fence_gap, fence_cpu = 0.0, 0.0
    if fence:
        fence_gap = fence["fence_ms"]["p50"] - fence["gpu_busy_ms"]["p50"]
        fence_cpu = fence["trace_submit_cpu_ms"]["p50"] + fence["render_cpu_ms"]["p50"]
    criteria = [
        common.Criterion(
            "프레임 간격 p95 (끌기, 실제 창, vsync 끔)",
            main["interval_ms"]["p95"],
            LIMIT_MS,
            "<=",
            "main",
            "ms",
            "draw 시작부터 다음 draw 시작까지. Qt, CPU, GPU, present 포함. 공식 측정 전까지 잠정",
        ),
        common.Criterion(
            "실제 GPU 시간 p95 (타임스탬프, 추적 + 렌더)",
            main["gpu_busy_ms"]["p95"],
            LIMIT_MS,
            "<=",
            "main",
            "ms",
            "계획의 on_submitted_work_done은 wgpu 0.32에서 TypeError. 대신 제출마다 타임스탬프. 공식 측정 전까지 잠정",
        ),
        common.Criterion(
            "시계 대조: 펜스 p50 - GPU 타임스탬프 p50 ≥ 0 (펜스가 GPU 시간을 담는다)",
            fence_gap if fence else "미측정",
            0.0,
            ">=",
            "fence",
            "ms",
            "타임스탬프 눈금이 크게 틀리면 음수가 된다",
        ),
        common.Criterion(
            "시계 대조: 펜스 p50 - GPU 타임스탬프 p50 ≤ CPU 기록 p50 + 1 ms",
            fence_gap if fence else "미측정",
            fence_cpu + FENCE_OWN_MS,
            "<=",
            "fence",
            "ms",
            "타임스탬프 눈금이 작게 틀리면 CPU 몫보다 커진다",
        ),
        common.Criterion(
            "vsync 켬: 놓친 vblank (200프레임의 5 %까지)",
            vsync["missed_vblanks"] if vsync else "미측정",
            VSYNC_MISS_LIMIT,
            "<=",
            "vsync",
            "회",
            "화면에 실제로 60 fps가 나오는지. 공식 측정 전까지 잠정",
        ),
        common.Criterion("끌기 중 읽기 횟수", main["reads"], 0, "==", "main", "회", "버퍼 map 전체를 계수"),
        common.Criterion(
            "비공개 API 곳 수 (뷰 층과 추적기)",
            n_spots,
            1,
            "<=",
            ", ".join(f"{name}: {found}" for name, found in spots.items()),
            "곳",
        ),
        common.Criterion("끌기 프레임 수", main["frames"], N_FRAMES, ">=", "main", "프레임"),
        common.Criterion(
            "새 표를 그린 프레임 수",
            main["new_table_frames"],
            math.ceil(0.99 * main["frames"]),
            ">=",
            "main",
            "프레임",
            "왕복 끝에서 포인터가 같은 픽셀에 머문 프레임만 빠질 수 있다",
        ),
        common.Criterion("부품 수", n_parts, N_PARTS, "==", "demo_scene", "개"),
        common.Criterion("분할기 수", n_splitters, N_SPLITTERS, ">=", "demo_scene", "개"),
        common.Criterion("추적 근원 광선 수", main["n_roots"], N_ROOTS, "==", "main", "개"),
        common.Criterion("표시 근원 광선 수", main["n_display"], N_DISPLAY, "==", "main", "개"),
        common.Criterion(
            "세대 최대 광선 / 근원 (직렬 분할기 2개의 최악 4)",
            counters["max_generation_over_roots"],
            3.99,
            ">=",
            "main",
            "배",
            "분기가 실제로 일어났는지",
        ),
        common.Criterion(
            "선분 버퍼: 최악 프레임 사용량",
            counters["seg_count"],
            main["max_segments"],
            "<=",
            "main",
            "개",
            "용량을 넘으면 뒤 세대가 잘린다(계획 345의 조기 신호)",
        ),
        common.Criterion("광선 버퍼 초과", counters["ray_overflow"], 0, "==", "main", "개"),
        common.Criterion(
            "마지막 프레임 선분 끝 vs CPU f64, 0.05 mm 밖 비율",
            final["far_fraction"],
            FINAL_MAX_FAR_FRACTION,
            "<=",
            "main",
            "",
            "끌고 난 표로 다시 계산. 양방향 최근접",
        ),
        common.Criterion(
            "마지막 프레임 선분 수 오차", final["segment_count_error"], FINAL_MAX_FAR_FRACTION, "<=", "main"
        ),
        common.Criterion(
            "안 쓰는 칸과 구분 칸이 NaN", final["unused_cells_nan"] and final["separators_nan"], True, "=="
        ),
        common.Criterion("화면의 광선 색 픽셀 수", pixels, 1000, ">=", "main", "px"),
        common.Criterion(
            "Qt 이벤트 지연 p95 (게시부터 GUI 스레드 처리까지)",
            main["event_latency_ms"]["p95"],
            EVENT_LIMIT_MS,
            "<=",
            "main",
            "ms",
            "계획 345의 조기 신호",
        ),
    ]
    return criteria


def build_controls(
    runs: dict[str, dict[str, Any]],
    source: str,
    zero_gap: dict[str, Any],
    capacity: dict[str, Any],
    stale: dict[str, Any],
) -> list[dict[str, Any]]:
    """Each estimator catches its planted defect. A control needs its run: a skipped run is a failed control."""
    main = runs["main"]
    controls: list[dict[str, Any]] = []

    def add(name: str, expected: str, observed: str, ok: bool) -> None:
        controls.append({"name": name, "expected": expected, "observed": observed, "ok": bool(ok)})

    def ran(name: str) -> dict[str, Any] | None:
        run = runs.get(name)
        if run is None or not run["interval_ms"]:
            add(f"{name} 대조", "실행됨", "실행 안 됨", False)
            return None
        return run

    run = ran("planted_20ms")
    if run:
        value = run["interval_ms"]["p95"]
        add("프레임마다 20 ms 지연을 심음", f"간격 p95 > {LIMIT_MS} ms", f"{value:.1f} ms", value > LIMIT_MS)
    run = ran("planted_trace_x3")
    if run:
        gpu = run["gpu_trace_ms"]["p50"]
        ratio = gpu / main["gpu_trace_ms"]["p50"]
        cpu = run["trace_submit_cpu_ms"]["p50"]
        add(
            "한 프레임에 추적을 3번 제출",
            "GPU 추적 시간 ≥ 2.5배, CPU 쪽 제출 시간은 그 절반 미만(CPU 시계로는 안 보임)",
            f"GPU {ratio:.2f}배 {gpu:.1f} ms, CPU {cpu:.2f} ms",
            ratio >= 2.5 and cpu < 0.5 * gpu,
        )
    run = ran("fence")
    if run:
        add(
            "프레임마다 펜스(4바이트 복사와 map)",
            "읽기 계수 = 프레임 수 이상",
            f"{run['reads']}회 / {run['frames']}프레임",
            run["reads"] >= run["frames"],
        )
    run = ran("bitmap_default")
    if run:
        value = run["interval_ms"]["p95"]
        add(
            "Qt 기본 present(bitmap)",
            "읽기 계수 > 0 (프레임 내려받기)",
            f"{run['reads']}회, 간격 p95 {value:.1f} ms",
            run["reads"] > 0,
        )
    run = ran("pick_events_default")
    if run:
        add(
            "pygfx 기본 enable_events=True",
            "포인터 이벤트마다 pick 읽기: 읽기 계수 ≥ 프레임 수",
            f"{run['reads']}회 / {run['frames']}프레임",
            run["reads"] >= run["frames"],
        )
    planted = source + "\n\ndef planted(obj):\n    return obj._wgpu_object\n"
    found = private_api_spots(planted)
    add("비공개 API 둘째 곳을 심음", "2곳으로 계수", str(found), len(found) == len(private_api_spots(source)) + 1)
    add(
        "버퍼를 작게(선분 10만, 세대 40만)",
        "용량 검사가 잡음",
        f"선분 {capacity['seg_count']:,} > {capacity['max_segments']:,}, 광선 초과 {capacity['ray_overflow']:,}",
        capacity["caught"],
    )
    add(
        "안 쓰는 칸을 NaN 대신 0으로",
        "떠도는 선 > 100 px, NaN 재실행 차이 0",
        f"늘어난 픽셀 {zero_gap['extra_with_zero']}, 재실행 차이 {zero_gap['repeat_changed']}, "
        f"NaN 때 {zero_gap['lit_nan']}",
        zero_gap["extra_with_zero"] > 100 and zero_gap["repeat_changed"] == 0 and zero_gap["lit_nan"] > 100,
    )
    add(
        "마지막 프레임 표를 0.8 mm 어긋남",
        f"0.05 mm 밖 비율 > {FINAL_MAX_FAR_FRACTION}",
        f"{stale['far_fraction']:.4f}",
        stale["far_fraction"] > FINAL_MAX_FAR_FRACTION,
    )
    return controls


def build_notes(
    runs: dict[str, dict[str, Any]],
    skipped: list[str],
    final: dict[str, Any],
    period: dict[str, float],
    clock_state: str,
) -> list[str]:
    """The Korean notes: every number from this run."""

    def line(name: str) -> str:
        run = runs.get(name)
        if run is None or not run["interval_ms"]:
            return f"{name}: 건너뜀"
        gpu = run["gpu_busy_ms"]
        gpu_text = f", GPU p95 {gpu['p95']:.1f}" if gpu else ""
        return f"{name}: 간격 p50 {run['interval_ms']['p50']:.1f}, p95 {run['interval_ms']['p95']:.1f}{gpu_text} ms"

    main = runs["main"]
    notes = [
        "GPU 시계: 계획의 on_submitted_work_done은 이 wgpu에서 동작하지 않는다"
        f"({clock_state}). 제출마다 타임스탬프를 넣고 끌기가 끝난 뒤 한 번 읽는다. "
        "끌기 중 읽기 없이 GPU의 실제 시간을 잰다. "
        f"tick = {period['period_ns']:.3f} ns (벽시계에 맞춤, 잔차 {period['residual_rms_ms']:.3f} ms).",
        f"창 {main['physical_size'][0]} × {main['physical_size'][1]} 물리 픽셀, 배율 {main['pixel_ratio']:.1f}, "
        f"pixel_scale {main['pixel_scale']:.0f}, ppaa {main['ppaa']}. 표시 2만은 근원 2만과 그 가지 전부(선분 "
        f"{main['counters']['seg_count']:,}개, 칸 {main['max_segments'] * main['stride']:,}개)이다.",
        "분기 세대(표시 근원, CPU f64, 마지막 프레임): " + ", ".join(str(n) for n in final["generation_sizes"]) + ".",
    ]
    fence = runs.get("fence")
    if fence and fence["fence_ms"]:
        notes.append(
            "펜스 대조(읽기가 들어간 직렬 측정, 계획의 시계에 가장 가까움): "
            f"프레임 시작부터 GPU 완료까지 p50 {fence['fence_ms']['p50']:.1f}, p95 {fence['fence_ms']['p95']:.1f} ms. "
            f"같은 실행의 GPU 타임스탬프 p50 {fence['gpu_busy_ms']['p50']:.1f}, "
            f"p95 {fence['gpu_busy_ms']['p95']:.1f} ms. "
            "펜스는 CPU가 프레임을 기록하는 시간과 펜스 자체의 복사·map을 담고 CPU와 GPU를 직렬로 만들어(그 실행은 "
            f"{fence['fps']:.1f} fps) GPU 시간이 아니므로 16.7 ms 판정에 쓰지 않고 타임스탬프 대조에만 쓴다. "
            "펜스를 계획의 시계로 본다면 이 값이 판정값이다: 리드 판단 필요."
        )
    vsync = runs.get("vsync")
    if vsync:
        notes.append(
            f"vsync 켬: {vsync['fps']:.2f} fps, 놓친 vblank {vsync['missed_vblanks']}회 "
            f"(간격 p95 {vsync['interval_ms']['p95']:.1f} ms는 present 대기의 흔들림이라 판정에 쓰지 않음)."
        )
    no_markers = runs.get("no_markers")
    if no_markers:
        notes.append(f"타임스탬프 표식의 영향: {line('main')}; {line('no_markers')}.")
    cavity = runs.get("cavity")
    if cavity:
        counters = cavity["counters"]
        notes.append(
            "최악 분기: 직렬 분할기 2개는 근원당 세대 4배로 main 실행의 값이다. "
            "순환 공진기(부품 10, 분할기 2, 출구 없음)는 "
            f"세대 {counters['max_generation']:,}개(용량 {cavity['max_rays']:,})로 광선 초과 "
            f"{counters['ray_overflow']:,}, 선분 요구 {counters['seg_count']:,}(용량 {cavity['max_segments']:,}), "
            f"추적 {counters['rays_traced_max']:,}개. "
            + "; ".join(line(name) for name in ("cavity", "cavity_depth16", "cavity_800k", "cavity_800k_depth12"))
            + ". 용량을 넘으면 세어서 버리고 멈추지 않으며 뒤 세대의 선이 잘린다. "
            "계획 165의 깊이 32에서 이 장면은 60 fps가 아니다. "
            "기준 장면(직렬)에는 해당하지 않고 사용자가 닫힌 공진기를 만들 때만 생기므로 게이트에 넣지 않았다: "
            "리드 판단 필요."
        )
    bitmap = runs.get("bitmap_default")
    pick = runs.get("pick_events_default")
    if bitmap and pick:
        notes.append(
            "뷰 층이 지켜야 할 설정: QRenderWidget 기본 present는 bitmap이라 "
            f"{line('bitmap_default')}, 읽기 {bitmap['reads']}회다. present_method='screen' 필요. "
            f"pygfx 기본 enable_events=True는 포인터 이벤트마다 pick 읽기를 한다(읽기 {pick['reads']}회 / "
            f"{pick['frames']}프레임). enable_events=False 필요. rendercanvas 기본 max_fps = 30도 올려야 한다."
        )
    fallback = runs.get("write_buffer_path")
    if fallback:
        notes.append(
            "계획의 예비 경로(pygfx 소유 버퍼 + 되읽기 + write_buffer, 비공개 API 0곳): "
            + line("write_buffer_path")
            + f", 읽기 {fallback['reads']}회. 비공개 API가 깨지는 업그레이드 때의 비용이다."
        )
    floated = runs.get("dock_float")
    if floated:
        notes.append(
            f"끌기 중 dock 분리·재결합: {floated['frames']}프레임 계속, winId 변경 {floated['win_id_changed']}, "
            + line("dock_float")
            + f", 최대 간격 {floated['interval_ms']['max']:.1f} ms."
        )
    preview = runs.get("ac53_preview")
    if preview:
        notes.append(
            f"AC-53 미리보기(M5, 비게이트): 삼각형 {preview['triangles']:,}개 + 그림자: " + line("ac53_preview") + "."
        )
    notes.append(
        "범위: "
        + "; ".join(
            line(name)
            for name in (
                "roots_50k",
                "roots_400k",
                "display_2k",
                "display_10k",
                "window_small",
                "window_full",
                "camera_close",
                "segments",
                "thin",
            )
        )
        + "."
    )
    if skipped:
        notes.append("시간 제한으로 건너뛴 실행: " + ", ".join(skipped) + ".")
    return notes


def run_all(
    runs: tuple[Run, ...], bench: Bench, window: BenchWindow
) -> tuple[dict[str, dict[str, Any]], list[str], Any]:
    """Every run in order, up to ``DEADLINE_S`` after the first. Returns (summaries, skipped, main's final frame)."""
    summaries: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    started = time.perf_counter()
    final = None
    for run in runs:
        if summaries and time.perf_counter() - started > DEADLINE_S:
            skipped.append(run.name)
            continue
        summary = run_drag(run, bench, window, keep_final=run.name == "main")
        final = summary.pop("final", final)
        summaries[run.name] = summary
        interval = summary["interval_ms"] or {"p50": math.nan, "p95": math.nan}
        print(
            f"{run.name}: {summary['frames']} frames, p50 {interval['p50']:.2f}, p95 {interval['p95']:.2f} ms",
            flush=True,
        )
    return summaries, skipped, final


def history_entry(
    env: dict[str, Any],
    verdict: str,
    main_run: dict[str, Any],
    fence: dict[str, Any] | None,
    vsync: dict[str, Any] | None,
    record: common.TimedRecord,
    other: dict[str, Any],
) -> dict[str, Any]:
    """One line about this run for ``<EXP>.history``."""
    return {
        "time_utc": env["time_utc"],
        "git_commit": env["git_commit"],
        "git_dirty": env["git_dirty"],
        "official": record.official,
        "verdict": verdict,
        "interval_p95_ms": main_run["interval_ms"]["p95"],
        "gpu_p95_ms": main_run["gpu_busy_ms"]["p95"],
        "fence_p95_ms": fence["fence_ms"]["p95"] if fence else None,
        "vsync_fps": vsync["fps"] if vsync else None,
        "vsync_missed": vsync["missed_vblanks"] if vsync else None,
        "other_cpu_pct": other["others_pct"],
    }


def read_history() -> list[dict[str, Any]]:
    """Every earlier real run of this experiment that left a line, so a result cannot hide a slower one."""
    try:
        text = (common.results_dir() / f"{EXP}.history.detail.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return list(json.loads(text)["runs"])


def history_note(history: list[dict[str, Any]], commit: str) -> str:
    """The spread over the runs of one commit, this one included."""
    same = [entry for entry in history if entry["git_commit"] == commit]
    parts = []
    for title, key in (("간격", "interval_p95_ms"), ("GPU", "gpu_p95_ms"), ("펜스", "fence_p95_ms")):
        values = [entry[key] for entry in same if entry[key] is not None]
        if values:
            parts.append(f"{title} p95 {min(values):.1f}~{max(values):.1f} ms")
    verdicts = ", ".join(f"{word} {n}회" for word, n in Counter(entry["verdict"] for entry in same).items())
    return (
        f"같은 커밋의 실제 창 실행 {len(same)}회(잠정, 다른 lane 부하에 따라 다름): "
        + ", ".join(parts)
        + f"; {verdicts}."
    )


def soak_blocks(intervals_ms: Any, block_s: float = SOAK_BLOCK_S) -> list[dict[str, float]]:
    """Interval statistics per ``block_s`` of a long drag: a machine that throttles shows it in the later blocks."""
    array = np.asarray(intervals_ms, dtype=float)
    ends = np.cumsum(array) * 1e-3
    blocks = []
    for block in range(int(math.ceil(ends[-1] / block_s)) if array.size else 0):
        stats = percentiles(array[(ends > block * block_s) & (ends <= (block + 1) * block_s)])
        if stats:
            blocks.append({"from_s": block * block_s, **stats})
    return blocks


def main_soak(run: Run) -> None:
    """One long drag: does the rate hold when the machine warms up? Not in the plan's row, so a sidecar file only."""
    with common.timed_section(gpu=True) as record, common.cpu_slots(1), common.gpu_exclusive():
        bench = Bench(view_device(), period_ns=0.0)
        window = BenchWindow()
        try:
            summary = run_drag(run, bench, window)
            screen = window.screen_info()
        finally:
            window.close()
    intervals = summary["samples"]["intervals_ms"]
    blocks = soak_blocks(intervals)
    common.write_detail(
        f"{EXP}.soak",
        {
            "run": _strip(summary),
            "blocks": blocks,
            "screen": screen,
            "timing": record.timing(samples_ms=[]),
            "env": common.env_info(),
        },
    )
    for block in blocks:
        print(f"{block['from_s']:5.0f} s: p50 {block['p50']:.2f}, p95 {block['p95']:.2f}, max {block['max']:.2f} ms")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offscreen", action="store_true", help="no window: a smoke test like OPTRAY_BENCH_QUICK=1")
    parser.add_argument(
        "--soak", action="store_true", help="one long drag in a real window; a sidecar file, no verdict"
    )
    args = parser.parse_args(argv)
    if args.offscreen:
        os.environ["OPTRAY_BENCH_QUICK"] = "1"
    offscreen = common.quick()
    if offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    else:
        os.environ.pop("QT_QPA_PLATFORM", None)
    if args.soak:
        main_soak(replace(SOAK, frames=60, present="bitmap", max_s=10.0) if offscreen else SOAK)
        return
    runs = tuple(replace(run, present="bitmap") for run in QUICK) if offscreen else RUNS
    source = Path(__file__).read_text(encoding="utf-8")
    spots = scan_private_spots()

    with common.timed_section(gpu=True) as record, common.cpu_slots(1), common.gpu_exclusive():
        other_before = common.other_cpu()
        device = view_device()
        info = device.adapter.info
        clock_state = plan_clock_state(device)
        period = timestamp_period_ns(device)
        bench = Bench(device, period["period_ns"])
        window = BenchWindow()
        window_opened = time.perf_counter()
        try:
            summaries, skipped, final_raw = run_all(runs, bench, window)
            screen = window.screen_info()
        finally:
            window.close()
        screen["window_seconds"] = time.perf_counter() - window_opened
        table, part = bench.scene("demo")
        zero_gap = zero_gap_control(bench)
        capacity = capacity_control(bench)
        other_after = common.other_cpu()

    main_run = summaries["main"]
    if not main_run["interval_ms"] or not main_run["gpu_busy_ms"]:
        common.write_result(
            EXP,
            "미완료",
            "실제 창에 프레임이 그려지지 않음(화면 꺼짐, 잠금 또는 표면 오류)",
            [],
            timing=record.timing(samples_ms=[]),
            params={"runs": {name: _strip(summary) for name, summary in summaries.items()}, "screen": screen},
        )
        print("no frames were drawn -> 미완료")
        return
    pos, direction = bench.rays("demo", runs[0].n_roots)
    n_shown = runs[0].n_display
    final = final_frame_check(
        final_raw["segments"],
        moved_table(table, part, final_raw["offset_mm"]),
        pos[:n_shown],
        direction[:n_shown],
        max_depth=runs[0].max_depth,
    )
    stale = final_frame_check(
        final_raw["segments"],
        moved_table(table, part, final_raw["offset_mm"] + 0.8),
        pos[:n_shown],
        direction[:n_shown],
        max_depth=runs[0].max_depth,
    )
    pixels = ray_pixels(final_raw["snapshot"])
    criteria = build_criteria(main_run, summaries.get("fence"), summaries.get("vsync"), spots, table, final, pixels)
    controls = build_controls(summaries, source, zero_gap, capacity, stale)
    notes = build_notes(summaries, skipped, final, period, clock_state)
    if offscreen:
        notes.insert(0, "오프스크린 시험: 판정 아님, 시간 수치는 의미 없음")
    passed = all(c.passed for c in criteria) and all(c["ok"] for c in controls)
    if offscreen:
        verdict = "미완료"
    else:
        verdict = "합격" if passed else "사용자 보고"
    env = common.env_info()
    entry = history_entry(env, verdict, main_run, summaries.get("fence"), summaries.get("vsync"), record, other_before)
    history = [*read_history(), entry]
    notes.append(history_note(history, env["git_commit"]))
    summary_ko = (
        f"실제 창 끌기 {main_run['frames']}프레임: 간격 p95 {main_run['interval_ms']['p95']:.1f} ms, "
        f"GPU p95 {main_run['gpu_busy_ms']['p95']:.1f} ms(타임스탬프), 읽기 {main_run['reads']}회, "
        f"비공개 API {sum(len(v) for v in spots.values())}곳(잠정)"
        + (f"; 순환 공진기는 {summaries['cavity']['fps']:.0f} fps(비게이트)" if "cavity" in summaries else "")
    )
    samples = main_run["samples"]
    timing = record.timing(
        samples_ms=samples["intervals_ms"],
        gpu_busy_samples_ms=samples["gpu_busy_ms"],
        gpu_trace_samples_ms=samples["gpu_trace_ms"],
        gpu_render_samples_ms=samples["gpu_render_ms"],
        gpu_busy_p95_ms=main_run["gpu_busy_ms"]["p95"],
        timestamp_period=period,
        adapter=f"{info['device']} | {info['backend_type']}",
        screen=screen,
        cpu_other_lane_before=other_before,
        cpu_other_lane_after=other_after,
    )
    run_table = {name: _strip(summary) for name, summary in summaries.items()}
    common.write_detail(f"{EXP}.history", {"runs": history})
    common.write_detail(
        EXP,
        {
            "runs": run_table,
            "main_seg_count_per_frame": samples["seg_count"],
            "final_frame": final,
            "stale_control": stale,
            "zero_gap_control": zero_gap,
            "capacity_control": capacity,
        },
    )
    common.write_result(
        EXP,
        verdict,
        summary_ko,
        criteria,
        negative_controls=controls,
        checked_range={
            "n_roots": sorted({s["n_roots"] for s in summaries.values()}),
            "n_display": sorted({s["n_display"] for s in summaries.values()}),
            "window_physical_px": sorted({tuple(s["physical_size"]) for s in summaries.values()}),
            "line": sorted({s["line"] for s in summaries.values()}),
            "triangles": sorted({s["triangles"] for s in summaries.values()}),
            "branching": "직렬 분할기 2개(세대 4배), 순환 공진기(용량까지 포화)",
            "drag_mm": 2.0 * SWEEP_PX * MM_PER_PX,
            "not_checked": "다른 GPU, 배터리 전원, 배율 1 모니터(pygfx가 2배 SSAA), 실제 사용자 마우스, 실제 gizmo, "
            "shader-f64를 켠 장치(E9가 장치 공유를 정한다)",
        },
        timing=timing,
        params={
            "on_submitted_work_done": clock_state,
            "private_spots": spots,
            "peak_memory_gb": getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**30,
            "pointer_hz": POINTER_HZ,
            "mm_per_px": MM_PER_PX,
            "max_fps": MAX_FPS,
            "runs": {
                name: {
                    key: summary[key]
                    for key in (
                        "frames",
                        "fps",
                        "missed_vblanks",
                        "interval_ms",
                        "gpu_trace_ms",
                        "gpu_render_ms",
                        "gpu_busy_ms",
                        "fence_ms",
                        "draw_cpu_ms",
                        "event_latency_ms",
                        "input_to_rendered_ms",
                        "reads",
                        "physical_size",
                        "triangles",
                    )
                }
                | {"counters": {k: summary["counters"].get(k) for k in ("seg_count", "max_generation", "ray_overflow")}}
                for name, summary in run_table.items()
            },
            "skipped": skipped,
        },
        proposals={
            "ac28.scene": "fast_gpu.demo_scene + demo_rays",
            "ac28.n_parts": N_PARTS,
            "ac28.n_roots": N_ROOTS,
            "ac28.n_display": N_DISPLAY,
            "ac28.frames": N_FRAMES,
            "ac28.max_rays": MAX_RAYS,
            "ac28.max_segments": MAX_SEGMENTS,
            "ac28.max_depth": fg.MAX_DEPTH,
        },
        notes_ko=notes,
    )
    print(summary_ko, "->", verdict)
    for control in controls:
        print(("OK  " if control["ok"] else "FAIL"), control["name"], control["observed"])
    for criterion in criteria:
        if not criterion.passed:
            print("failed:", criterion.name, criterion.value, criterion.op, criterion.limit)


if __name__ == "__main__":
    main()
