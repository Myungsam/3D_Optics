"""Generate ``tests/data/bench_v11_golden.npz``, the v1.1 golden (lane p0-golden, plan lines 373, 377, 391; gate G0).

The golden freezes what tag ``v1.1`` computes through ``Session``. ``tests/integration/test_v11_golden.py`` recomputes
the same scenes with the current code and compares bits, so later waves can prove the wave engine unchanged.

Run from any checkout, no other input (the first command makes the detached worktree and its own venv when missing)::

    uv run python scripts/make_v11_golden.py                       # regenerates the npz from tag v1.1
    uv run python scripts/make_v11_golden.py --check-determinism   # current code under variations vs the npz
    uv run python scripts/make_v11_golden.py --routes              # the pop4 legs each scene takes

Provenance: the arrays come from a child process of ``<tree>/.venv`` in the detached worktree (default
``%LOCALAPPDATA%/optray/worktrees/p0-v11``). The child refuses to write unless ``optray.__file__`` lies in that tree's
``src``, that tree's HEAD is the tag's commit and its tracked files are clean (:func:`provenance_problems`). The zip
members carry no timestamp and the metadata no clock, so a regeneration gives the same file, byte for byte.

Content (plan 391)
------------------
- ``LENS_SCENES``: LA1131, 45-089, AL100200G, MPD124-M01, five planes each: ``section_at`` intensity
  (``SectionResult.wave``) and the ``cache.at`` complex ``Field``. MPD124-M01 is a mirror and has no glass, so its plane
  in place of "inside the glass" is ``after_mirror``, just behind the mirror hit. ``None`` as a plane is the end of
  ``s_range()``.
- ``PARAXIAL_SCENES``: the on-axis PARAXIAL scenes of AC-8, AC-9, AC-13, AC-14, AC-15, two planes each, ``cache.at``
  ``Field`` only (the h = 0, θ = 0 bit proof of a later off-axis PARAXIAL operator). AC-13, AC-14 and AC-15 run LED or
  mask jobs in their own tests, which have no ``cache.at``. Here AC-13 is the on-axis point source that an LED section
  builds, AC-14 the mask build's carrier (a TEM00 waist on the mask plane) without the mask, AC-15 its plane wave.
- ``led``: one LED section on LA1131, AC-19's emitter and spectrum with a 10 mrad Gaussian pattern (AC-19's Lambertian
  fills this f/2 lens, whose replays alias at N = 256). ``mask``: one mask image (AC-14 "F", LA1131 at m = -1).

Grid: :data:`GRID` is ``n = preview_n = 256`` with adaptation on, capped at 512: the app's preview tier (N = 256, cap
``GridSpec().n``, ``auto_promote`` on), so the golden runs the adaptive paths a user runs (caustic Debye, concentric
hand-off, Fresnel focus padding and the reroutes all need ``auto_promote``). A plane may therefore sit on an adapted
grid; ``u`` and ``wave`` then have that plane's own shape, between 256² and the cap (listed in the metadata).

Sources: the plan names none, so they are chosen to cover the routes at a small size: LA1131 w0 = 2.5 mm (caustic Debye,
ASM + Fresnel at the focus), 45-089 and AL100200G the AC-18 beam (Debye with a clipping aperture; Fresnel, two-step
Fresnel), MPD124-M01 the AC-8 beam (mirror, COORDBRK, Debye). ``--routes`` prints the legs. Not covered:
``surface_model`` thin and hybrid, M² ≠ 1 (GSM), full-tier grids above the cap.

Threads: the bits do not depend on the engine's thread budget or FFT workers (``--check-determinism``), but they do
depend on OpenBLAS's thread count: ``wave.resample``'s ``ry @ a @ rx.T`` in the LED section gives other last bits at
another count, and the default count is the number of cores. So every scene runs under :func:`single_thread_blas`, in
the generator and in the test. The app itself does not pin it.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

import optray
from optray.config import repo_root
from optray.contracts.engine_api import ProgressUpdate, SectionResult
from optray.contracts.source_imaging_types import (
    LaserSource,
    LedSource,
    Mask,
    PlaneWaveSource,
    PointSource,
    Source,
    Spectrum,
)
from optray.contracts.wave_types import Field, GridSpec
from optray.contracts.zmx_types import Aperture, LensSystem, build_system, make_surface, paraxial_surface
from optray.engine.session import Session, laser_output_waist

V11_TAG = "v1.1"
V11_COMMIT = "f503f3ac8a5f65df8c234de17626f6fef08c33b7"
"""The commit of tag ``v1.1`` (an annotated tag: ``git rev-parse v1.1`` alone gives the tag object)."""

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "tests" / "data" / "bench_v11_golden.npz"

GRID = GridSpec(n=256, preview_n=256, n_max=512)
"""The app's preview tier (module docstring). ``preview_n == n``: the session builds one tier."""

READY_TIMEOUT_S = 600.0  # hang guards only (loaded machine)
JOB_TIMEOUT_S = 1200.0
SLOTS = 2
ZMX_DIR = ("tests", "data", "zmx")
TEM00 = (1.0, 1.0)  # m2 of a single-mode laser

AC18_BEAM = LaserSource(0.6328, (1.0, 1.0), -50.0, TEM00)  # [ac18]: test_ac18_laser_latency.py _laser


@dataclass(frozen=True)
class LensScene:
    part: str  # ZMX file stem
    source: LaserSource
    planes: tuple[tuple[str, float | None], ...]  # (name, s in mm); None = the end of s_range()


LENS_SCENES = (
    LensScene(
        "LA1131",
        LaserSource(0.6328, (2.5, 2.5), -20.0, TEM00),
        (("before", -5.0), ("glass", 2.67), ("behind", 17.0), ("focus", 51.8067), ("end", None)),
    ),
    LensScene(
        "45-089",
        AC18_BEAM,  # glass: the second gap of the cemented doublet (its entry runs both first surfaces)
        (("before", -5.0), ("glass", 2.485), ("behind", 4.0), ("focus", 7.3507), ("end", None)),
    ),
    LensScene(
        "AL100200G",
        AC18_BEAM,
        (("before", -5.0), ("glass", 9.5), ("behind", 66.0), ("focus", 207.9113), ("end", None)),
    ),
    LensScene(
        "MPD124-M01",
        LaserSource(0.55, (2.0, 2.0), 0.0, TEM00),  # [ac08.MPD124]; the mirror hit is at s = 68.76
        (("before", 30.0), ("after_mirror", 69.0), ("behind", 90.0), ("focus", 119.5606), ("end", None)),
    ),
)


def _ac08_system() -> LensSystem:
    return build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, 100.0, 200.0), make_surface(2)],
        wavelengths_um=(0.6328,),
    )


def _ac09_system() -> LensSystem:
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, 100.0, 100.0, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(0.5875618,),
        enpd_mm=10.0,
    )


def _ac13_system() -> LensSystem:
    return build_system(
        [make_surface(0, thickness=200.0), paraxial_surface(1, 100.0, 200.0), make_surface(2)],
        wavelengths_um=(0.6328,),
    )


def _ac14_system() -> LensSystem:
    return build_system(
        [make_surface(0, thickness=200.0), paraxial_surface(1, 100.0, 200.0), make_surface(2)],
        wavelengths_um=(0.55,),
    )


def _ac15_system() -> LensSystem:
    stop = make_surface(
        2,
        thickness=100.0,
        apertures=(Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, False),),
        semi_diameter=1.0,
        semi_diameter_auto=False,
        is_stop=True,
    )
    return build_system(
        [
            make_surface(0, thickness=100.0),
            paraxial_surface(1, 100.0, 100.0),
            stop,
            paraxial_surface(3, 100.0, 100.0),
            make_surface(4),
        ],
        wavelengths_um=(0.5,),
    )


@dataclass(frozen=True)
class ParaxialScene:
    name: str
    system: Callable[[], LensSystem]
    source: Source
    planes: tuple[tuple[str, float], ...]


PARAXIAL_SCENES = (
    ParaxialScene("ac08", _ac08_system, LaserSource(0.6328, (1.0, 1.0), 0.0, TEM00), (("mid", 50.0), ("focus", 100.0))),
    ParaxialScene("ac09", _ac09_system, PlaneWaveSource(0.5875618, 10.0), (("mid", 50.0), ("focus", 100.0))),
    ParaxialScene(
        "ac13",
        _ac13_system,
        PointSource(0.6328, (0.0, 0.0), 200.0, 0.006),  # 0.006: cone_na of the AC-13 Gaussian LED (0.00604 at 10 µm)
        (("mid", 100.0), ("image", 200.0)),
    ),
    ParaxialScene(
        "ac14", _ac14_system, LaserSource(0.55, (1.0, 1.0), -200.0, TEM00), (("mid", 100.0), ("image", 200.0))
    ),
    ParaxialScene(
        "ac15",
        _ac15_system,
        PlaneWaveSource(0.5, 2.5 * math.sqrt(2.0)),  # lights the AC-15 cell
        (("fourier", 100.0), ("image", 300.0)),
    ),
)

LED_PART = "LA1131"
LED_SOURCE = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "gaussian", 0.01, 100.0)  # object 100 mm before V1
LED_S_MM = 100.0  # about the paraxial image, 100.08 mm at 530 nm: past the image surface, so s_end_mm is used

MASK_PART = "LA1131"
MASK_DISTANCE_MM = 99.32068745636731  # the LA1131 conjugate with m = -1 at 0.55 µm (AC-14)
MASK_OUT_S_MM = 101.14411105050385
# test_ac14 _led_over_mask
MASK_SOURCE = LedSource((0.1, 0.1), Spectrum(0.55, 0.0), "lambertian", 1.0, MASK_DISTANCE_MM)

SCENE_NAMES: tuple[str, ...] = (
    *(s.part for s in LENS_SCENES),
    *(s.name for s in PARAXIAL_SCENES),
    "led",
    "mask",
)


def _f_mask(size_mm: float = 1.0, n: int = 256) -> Mask:
    """The asymmetric off-centre "F" of AC-14 (``test_ac14_2f2f._f_mask``)."""
    dx = size_mm / 100.0
    ax = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(ax, ax)
    u = (x - 0.25 * size_mm) / size_mm
    v = (y + 0.2 * size_mm) / size_mm
    stem = (-0.35 <= u) & (u <= -0.15) & (np.abs(v) <= 0.5)
    top = (-0.35 <= u) & (u <= 0.35) & (0.3 <= v) & (v <= 0.5)
    middle = (-0.35 <= u) & (u <= 0.2) & (-0.05 <= v) & (v <= 0.15)
    return Mask(t=(stem | top | middle).astype(np.float64), dx_mm=dx, dy_mm=dx, periodic=False, name="F")


# --- thread settings ------------------------------------------------------------------------------------------------


def openblas_threads() -> list[tuple[Callable[[], int], Callable[[int], object]]]:
    """(get, set) of the thread count of numpy's and of scipy's own OpenBLAS (this project has no threadpoolctl)."""
    pairs = []
    for module, suffix in ((np, "64_"), (scipy, "")):
        libs = Path(module.__file__).parents[1] / f"{module.__name__}.libs"
        found = list(libs.glob("libscipy_openblas*"))
        if len(found) != 1:
            raise RuntimeError(f"expected one OpenBLAS in {libs}, found {found}")
        lib = ctypes.CDLL(str(found[0]))
        pairs.append(
            (
                getattr(lib, f"scipy_openblas_get_num_threads{suffix}"),
                getattr(lib, f"scipy_openblas_set_num_threads{suffix}"),
            )
        )
    return pairs


@contextlib.contextmanager
def single_thread_blas() -> Iterator[None]:
    """OpenBLAS on one thread for the block, whatever the core count or ``OPENBLAS_NUM_THREADS`` (module docstring)."""
    pairs = openblas_threads()
    before = [get() for get, _ in pairs]
    for _, set_threads in pairs:
        set_threads(1)
    try:
        yield
    finally:
        for (_, set_threads), n in zip(pairs, before, strict=True):
            set_threads(n)


# --- running a scene through Session --------------------------------------------------------------------------------


@contextlib.contextmanager
def _session() -> Iterator[Session]:
    with single_thread_blas(), contextlib.closing(Session()) as session:
        yield session


def _zmx(part: str) -> Path:
    return repo_root().joinpath(*ZMX_DIR) / f"{part}.zmx"


def _wait_ready(session: Session) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        st = session.cache_status()
        if st.generation == session.generation:
            if st.state == "ready":
                return
            if st.state in ("failed", "cancelled", "idle"):
                raise RuntimeError(f"cache build ended {st.state}: {st.message}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"cache not ready after {READY_TIMEOUT_S} s: {st}")
        time.sleep(0.002)


def _run_job(start: Callable[[Callable[[ProgressUpdate], None]], object]) -> ProgressUpdate:
    """The terminal update of a progressive job, which holds the last image."""
    done = threading.Event()
    terminal: list[ProgressUpdate] = []

    def on_progress(update: ProgressUpdate) -> None:
        if update.done:
            terminal.append(update)
            done.set()

    start(on_progress)
    if not done.wait(JOB_TIMEOUT_S):
        raise TimeoutError(f"job not done after {JOB_TIMEOUT_S} s")
    last = terminal[0]
    if last.failed or last.cancelled or last.image is None or last.is_preview or last.n_done != last.n_total:
        raise RuntimeError(f"job did not finish: {last.message!r} ({last.n_done}/{last.n_total})")
    return last


def field_arrays(key: str, field: Field) -> dict[str, np.ndarray]:
    """Every attribute of a ``Field`` as arrays, so the bit comparison covers the grid, label, frame and reference."""
    return {
        f"{key}/u": np.array(field.u),
        f"{key}/scalars": np.array([field.dx, field.dy, field.wl0_um, field.n, field.s_mm], dtype=np.float64),
        f"{key}/frame": np.array(field.frame.matrix, dtype=np.float64),
        f"{key}/representation": np.array(field.representation),
        f"{key}/ref_Q": np.empty(0, np.complex128) if field.ref_Q is None else np.array(field.ref_Q),
        f"{key}/ref_R": np.empty(0, np.float64) if field.ref_R is None else np.array(field.ref_R, dtype=np.float64),
    }


def section_arrays(key: str, section: SectionResult) -> dict[str, np.ndarray]:
    return {
        f"{key}/wave": np.array(section.wave),
        f"{key}/section_scalars": np.array([section.s_mm, section.dx_mm, section.dy_mm], dtype=np.float64),
    }


def _plane_info(field: Field, section: SectionResult | None, session: Session, s_mm: float) -> dict[str, object]:
    power = float(np.sum(np.abs(field.u.astype(np.complex128)) ** 2) * field.dx * field.dy)
    info: dict[str, object] = {
        "s_mm": s_mm,
        "shape": list(field.u.shape),
        "dx_mm": field.dx,
        "representation": field.representation,
        "power": power,
        "finite": bool(np.all(np.isfinite(field.u))),
        "warnings": sorted({code for code, _ in session._full.warnings_at(s_mm)}),  # type: ignore[union-attr]
    }
    if section is not None:
        ny, nx = section.medium_mask.shape
        info["centre_in_glass"] = bool(section.medium_mask[ny // 2, nx // 2])
        info["radius_wave_mm"] = list(section.radius_wave_mm)
    return info


Order = Callable[[tuple], Iterable]


def run_lens(scene: LensScene, order: Order = iter) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    arrays: dict[str, np.ndarray] = {}
    info: dict[str, object] = {}
    with _session() as session:
        session.set_grid(GRID)
        result = session.open_lens(_zmx(scene.part))
        if not result.ok:
            raise RuntimeError(f"{scene.part}: {result.message}")
        session.set_source(scene.source)
        _wait_ready(session)
        lo, hi = session.s_range()
        arrays[f"{scene.part}/s_range"] = np.array([lo, hi], dtype=np.float64)
        for name, s in order(scene.planes):
            s_mm = hi if s is None else s
            key = f"{scene.part}/{name}"
            section = session.section_at(s_mm)
            field = session._full.at(s_mm)  # type: ignore[union-attr]  # the cache section_at serves
            arrays |= section_arrays(key, section) | field_arrays(key, field)
            info[name] = _plane_info(field, section, session, s_mm)
        waist = laser_output_waist(session.system, session._glass_provider(), scene.source)  # type: ignore[arg-type]
        info["focus"] |= {"abcd_waist_s_mm": float(waist[0]), "abcd_z_r_mm": float(waist[1])}  # type: ignore[operator]
    return arrays, info


def run_paraxial(scene: ParaxialScene, order: Order = iter) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    arrays: dict[str, np.ndarray] = {}
    info: dict[str, object] = {}
    with _session() as session:
        session.set_grid(GRID)
        session.set_source(scene.source)
        session.set_system(scene.system())
        _wait_ready(session)
        arrays[f"{scene.name}/s_range"] = np.array(session.s_range(), dtype=np.float64)
        for name, s_mm in order(scene.planes):
            field = session._full.at(s_mm)  # type: ignore[union-attr]
            arrays |= field_arrays(f"{scene.name}/{name}", field)
            info[name] = _plane_info(field, None, session, s_mm)
    return arrays, info


def _job_arrays(key: str, update: ProgressUpdate, s_mm: float) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    image = np.array(update.image)
    arrays = {
        f"{key}/wave": image,
        f"{key}/section_scalars": np.array([s_mm, update.dx_mm, update.dy_mm], dtype=np.float64),
    }
    info: dict[str, object] = {
        "image": {
            "s_mm": s_mm,
            "shape": list(image.shape),
            "dx_mm": update.dx_mm,
            "n_total": update.n_total,
            "finite": bool(np.all(np.isfinite(image))),
            "warnings": sorted({code for code, _ in update.warnings}),
        }
    }
    return arrays, info


def run_led() -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with _session() as session:
        session.set_grid(GRID)
        session.open_lens(_zmx(LED_PART))
        session.set_source(LED_SOURCE)
        update = _run_job(lambda cb: session.start_led_section(LED_S_MM, cb))
        if update.s_mm != LED_S_MM:
            raise RuntimeError(f"LED section moved to s = {update.s_mm}")
    return _job_arrays("led", update, LED_S_MM)


def run_mask() -> tuple[dict[str, np.ndarray], dict[str, object]]:
    mask = _f_mask()
    with _session() as session:
        session.set_grid(dataclasses.replace(GRID, dx_mm=mask.dx_mm, dy_mm=mask.dy_mm))
        session.open_lens(_zmx(MASK_PART))
        session.set_source(MASK_SOURCE)
        update = _run_job(lambda cb: session.start_mask_imaging(mask, MASK_OUT_S_MM, cb))
    return _job_arrays("mask", update, MASK_OUT_S_MM)


def compute_scene(name: str, order: Order = iter) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """The arrays of one scene (keys ``<scene>/...``, e.g. ``ac08/focus/u``) and a report of its planes (not compared).
    ``order`` reorders the plane queries (determinism check only)."""
    for lens in LENS_SCENES:
        if lens.part == name:
            return run_lens(lens, order)
    for par in PARAXIAL_SCENES:
        if par.name == name:
            return run_paraxial(par, order)
    if name == "led":
        return run_led()
    if name == "mask":
        return run_mask()
    raise ValueError(f"unknown scene {name!r}")


def compute_all(
    order: Order = iter, scenes: tuple[str, ...] = SCENE_NAMES
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    arrays: dict[str, np.ndarray] = {}
    info: dict[str, object] = {}
    for name in scenes:
        t0 = time.perf_counter()
        scene_arrays, scene_info = compute_scene(name, order)
        arrays |= scene_arrays
        info[name] = scene_info
        print(f"  {name}: {time.perf_counter() - t0:.2f} s", flush=True)
    return arrays, info


# --- the bit comparison ----------------------------------------------------------------------------------------------


def _difference(a: np.ndarray, b: np.ndarray) -> str:
    bits_a = np.frombuffer(a.tobytes(), dtype=np.uint8).reshape(a.size, -1)
    bits_b = np.frombuffer(b.tobytes(), dtype=np.uint8).reshape(b.size, -1)
    n = int(np.count_nonzero(np.any(bits_a != bits_b, axis=1)))
    if a.dtype.kind not in "fc":
        return f"{n} of {a.size} elements differ: {a!r} vs {b!r}"
    scale = float(np.max(np.abs(a)))
    worst = float(np.max(np.abs(a.astype(np.complex128) - b.astype(np.complex128))))
    return f"{n} of {a.size} elements differ, worst |Δ| {worst:.3g} on a largest |value| of {scale:.3g}"


def compare(golden: dict[str, np.ndarray], fresh: dict[str, np.ndarray]) -> list[str]:
    """Why ``fresh`` is not ``golden``, bit for bit; empty when it is. NaN payloads and -0.0 count."""
    problems = []
    for key in sorted(golden.keys() | fresh.keys()):
        if key not in fresh:
            problems.append(f"{key}: missing from this run")
        elif key not in golden:
            problems.append(f"{key}: not in the golden")
        elif golden[key].dtype != fresh[key].dtype or golden[key].shape != fresh[key].shape:
            problems.append(f"{key}: {golden[key].dtype} {golden[key].shape} vs {fresh[key].dtype} {fresh[key].shape}")
        elif golden[key].tobytes() != fresh[key].tobytes():
            problems.append(f"{key}: {_difference(golden[key], fresh[key])}")
    return problems


def load_golden(path: Path = GOLDEN_PATH) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """(arrays, metadata) of the npz; there are no pickles in it."""
    with np.load(path) as npz:
        arrays = {key: npz[key] for key in npz.files}
    return arrays, json.loads(str(arrays.pop("meta")))


# --- provenance and generation --------------------------------------------------------------------------------------


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


def provenance_problems(
    tree: Path, optray_file: Path, top_level: Path, head: str, tag_commit: str, dirty: str
) -> list[str]:
    """Why a generation in ``tree`` would not be tag v1.1; empty when it is."""
    problems = []
    if not optray_file.resolve().is_relative_to((tree / "src").resolve()):
        problems.append(f"optray is imported from {optray_file}, not from {tree / 'src'}")
    if top_level.resolve() != tree.resolve():
        problems.append(f"{tree} is inside the git tree {top_level}, it is no worktree of its own")
    if head != tag_commit or head != V11_COMMIT:
        problems.append(f"HEAD is {head}, {V11_TAG} is {tag_commit}, expected {V11_COMMIT}")
    if dirty:
        problems.append(f"the worktree has local changes: {dirty[:200]}")
    return problems


def check_scene_facts(info: dict[str, object]) -> None:
    """The planes are what their names say (before writing; a label cannot silently drift off its plane)."""
    for lens in LENS_SCENES:
        report = info[lens.part]
        focus = report["focus"]  # type: ignore[index]
        if abs(focus["s_mm"] - focus["abcd_waist_s_mm"]) > 0.05 * focus["abcd_z_r_mm"]:
            raise RuntimeError(f"{lens.part}: the focus plane is off the ABCD waist: {focus}")
        for name, _ in lens.planes:
            in_glass = report[name]["centre_in_glass"]  # type: ignore[index]
            if in_glass != (name == "glass"):
                raise RuntimeError(f"{lens.part} {name}: centre pixel in glass = {in_glass}")
    for scene, report in info.items():
        for plane in report.values():  # type: ignore[attr-defined]
            if not plane["finite"] or max(plane["shape"]) > GRID.n_max:
                raise RuntimeError(f"{scene}: bad plane {plane}")


def _generate(tree: Path, out: Path) -> None:
    optray_file = Path(optray.__file__)
    head = _git(tree, "rev-parse", "HEAD")
    tag_commit = _git(tree, "rev-parse", f"{V11_TAG}^{{commit}}")
    top_level = Path(_git(tree, "rev-parse", "--show-toplevel"))
    dirty = _git(tree, "status", "--porcelain")
    print(f"tree {tree}\noptray {optray_file}\nHEAD {head}\n{V11_TAG} {tag_commit}")
    print(f"numpy {np.__version__} scipy {scipy.__version__}")
    problems = provenance_problems(tree, optray_file, top_level, head, tag_commit, dirty)
    if problems:
        raise SystemExit("refusing to write the golden:\n" + "\n".join(problems))
    arrays, info = compute_all()
    check_scene_facts(info)
    from numpy._core._multiarray_umath import __cpu_features__  # noqa: PLC0415 - only for the record

    meta = {
        "plan": "plan 391",
        "tag": V11_TAG,
        "commit": head,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_features": sorted(k for k, on in __cpu_features__.items() if on),
        "grid": dataclasses.asdict(GRID),
        "blas_threads": 1,
        "planes": info,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, meta=np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True)), **arrays)
    os.replace(tmp, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}: {len(arrays)} arrays, {out.stat().st_size / 2**20:.2f} MB, sha256 {sha}")


def _default_tree() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "optray" / "worktrees" / "p0-v11"


def _ensure_tree(tree: Path) -> Path:
    """The detached worktree at the tag with its own venv; returns its Python."""
    if not (tree / ".git").exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(tree), V11_TAG], cwd=GOLDEN_PATH.parent, check=True)
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(tree / ".venv")}
    subprocess.run(["uv", "sync", "--frozen"], cwd=tree, env=env, check=True)
    return tree / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


@contextlib.contextmanager
def _slots() -> Iterator[None]:
    """The pytest slots of this run (more than 20 s of CPU, lane rule 8)."""
    sys.path.insert(0, str(GOLDEN_PATH.parents[2]))
    from tests._infra import locks  # noqa: PLC0415 - only this driver needs it

    locks.wait_while_perf_pending()
    with locks.acquire_slots(SLOTS):
        yield


def _driver(tree: Path, out: Path) -> None:
    python = _ensure_tree(tree)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # optray must come from the tree's own venv
    env |= {"OPTRAY_WORKTREE": str(tree), "PYTHONIOENCODING": "utf-8"}
    with _slots():
        subprocess.run(
            [str(python), str(Path(__file__).resolve()), "--child", "--tree", str(tree), "--out", str(out)],
            cwd=tree,
            env=env,
            check=True,
        )


# --- determinism check (current code against the golden) -------------------------------------------------------------


def _set_thread_budget(n: int) -> None:
    from optray.engine import scheduler, session  # noqa: PLC0415
    from optray.wave import fft  # noqa: PLC0415

    scheduler.LANE_THREAD_BUDGET.update(interactive=n, background=n)
    session.SECTION_FFT_THREADS = max(1, n - 1)
    fft.FFT_THREADS_DEFAULT = n


def _set_fft_workers(n: int) -> None:
    from optray.wave import fft  # noqa: PLC0415

    fft.workers = lambda requested=None: n


def _no_warm() -> None:
    from optray.engine import session  # noqa: PLC0415

    session.WARM_DELAY_S = 1e6  # the warm job waits out every query; each entry is made by its query


def _warm_first() -> None:
    real = Session.section_at

    def section_at(self: Session, s_mm: float, **kw: object) -> SectionResult:
        self._full.warm_interiors()  # type: ignore[union-attr]  # every entry made first, on this thread's budget
        return real(self, s_mm, **kw)  # type: ignore[arg-type]

    Session.section_at = section_at  # type: ignore[method-assign]


def _keep_kernels() -> None:
    from optray.engine import session  # noqa: PLC0415

    session.clear_caches = lambda: None  # kernels of the scenes before stay in the process-wide caches


def _no_blas_pin() -> None:
    globals()["single_thread_blas"] = contextlib.nullcontext


@dataclass(frozen=True)
class Variation:
    env: tuple[tuple[str, str], ...] = ()
    change: Callable[[], None] | None = None  # in-process, before the run
    order: Order = iter
    scenes: tuple[str, ...] = SCENE_NAMES
    passes: int = 1  # the last pass is compared
    differs: bool = False  # a negative control: this one must differ from the golden


VARIATIONS: dict[str, Variation] = {
    "repeat": Variation(),
    "hash_seed": Variation(env=(("PYTHONHASHSEED", "12345"),)),
    "blas_env_4": Variation(env=(("OPENBLAS_NUM_THREADS", "4"), ("OMP_NUM_THREADS", "4"))),
    "budget_1": Variation(change=lambda: _set_thread_budget(1)),
    "budget_8": Variation(change=lambda: _set_thread_budget(8)),
    "fft_workers_4": Variation(change=lambda: _set_fft_workers(4)),
    "planes_reversed": Variation(order=reversed),
    "no_warm": Variation(change=_no_warm),
    "warm_first": Variation(change=_warm_first),
    "kept_kernels": Variation(change=_keep_kernels, scenes=SCENE_NAMES[::-1]),
    "second_pass": Variation(passes=2),
    "no_blas_pin": Variation(change=_no_blas_pin, differs=True),
}


def _variation_child(name: str, out: Path) -> None:
    variation = VARIATIONS[name]
    if variation.change is not None:
        variation.change()
    for _ in range(variation.passes):
        arrays, _ = compute_all(variation.order, variation.scenes)
    np.savez(out, **arrays)


def _check_determinism(names: list[str]) -> int:
    golden, _ = load_golden()
    failed = 0
    with _slots(), tempfile.TemporaryDirectory() as tmp:
        for name in names:
            variation = VARIATIONS[name]
            out = Path(tmp) / f"{name}.npz"
            env = {**os.environ, **dict(variation.env), "PYTHONIOENCODING": "utf-8"}
            cmd = [sys.executable, str(Path(__file__).resolve()), "--variation-child", name, "--out", str(out)]
            t0 = time.perf_counter()
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            with np.load(out) as npz:
                problems = compare(golden, {key: npz[key] for key in npz.files})
            out.unlink()
            verdict = "ok" if bool(problems) == variation.differs else "FAILED"
            failed += verdict == "FAILED"
            control = " (negative control: must differ)" if variation.differs else ""
            clock = f"{time.perf_counter() - t0:.1f} s"
            print(f"{verdict} {name}{control}: {len(problems)} of {len(golden)} arrays differ, {clock}", flush=True)
            for problem in problems[:20]:
                print(f"    {problem}", flush=True)
    return 1 if failed else 0


# --- route report ----------------------------------------------------------------------------------------------------


def _routes() -> None:
    """Which pop4 legs each scene takes, build and queries (a read-only spy; no file is written)."""
    from optray.wave.propagators import pop4 as pop4_mod  # noqa: PLC0415

    seen: set[str] = set()
    lock = threading.Lock()
    real = pop4_mod.Pop4.__call__

    def spy(self, field, pilot, ds, medium):  # type: ignore[no-untyped-def]
        if ds != 0.0 and self.plan is None:
            _, _, route, cur = self._route(field, pilot, ds)
            legs = "+".join(kind for kind, _, _ in self._legs(route, cur, pilot))
            with lock:
                seen.add(legs)
        return real(self, field, pilot, ds, medium)

    pop4_mod.Pop4.__call__ = spy  # type: ignore[method-assign]
    union: set[str] = set()
    for name in SCENE_NAMES:
        seen.clear()
        _, info = compute_scene(name)
        union |= seen
        sizes = [plane["shape"][0] for plane in info.values()]  # type: ignore[index]
        print(f"{name}: legs {sorted(seen)} N per plane {sizes}", flush=True)
    print(f"all legs: {sorted(union)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=Path, default=None, help="the detached v1.1 worktree (default: p0-v11)")
    parser.add_argument("--out", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--child", action="store_true", help="internal: generate in this process")
    parser.add_argument("--variation-child", choices=VARIATIONS, help="internal: run under this variation")
    parser.add_argument("--check-determinism", nargs="*", choices=VARIATIONS, help="variations to run (default: all)")
    parser.add_argument("--routes", action="store_true")
    args = parser.parse_args()
    tree = args.tree if args.tree is not None else _default_tree()
    if args.child:
        _generate(tree, args.out)
    elif args.variation_child:
        _variation_child(args.variation_child, args.out)
    elif args.check_determinism is not None:
        return _check_determinism(args.check_determinism or list(VARIATIONS))
    elif args.routes:
        with _slots():
            _routes()
    else:
        _driver(tree, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
