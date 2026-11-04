"""STEP import in a child process: the prototype measured by experiment E8 (plan line 412, AC-57, AC-58, M5 step-child).

OCP holds the GIL for seconds, so the first triangulation runs in a child process and the parent only ever reads the
cache. This file holds both halves because they share the cache format. Importing it does not import ``OCP``: only the
child calls ``_ocp()``, and a parent can check itself with ``ocp_in_process()``.

Parent side::

    settings = MeshSettings(linear_mm=0.02, angular_rad=0.2, budget=800_000)
    mesh = import_step(step_path, cache_dir, settings, threads=1, timeout_s=300.0)
    mesh.vertices, mesh.normals, mesh.triangles, mesh.part_ranges, mesh.header, mesh.report

``import_step`` returns the cached mesh when there is one and starts no process then; otherwise it runs the child and
reads what the child wrote. ``load_cached`` is the cache half alone. ``start_mesh_child`` returns the ``MeshJob`` behind
it for a caller that wants to cancel: ``job.close()`` kills the child and removes its temporary files by name, so no
folder is ever scanned (rule of ``tests/unit/infra/test_no_folder_scan.py`` for M5). ``build_step``, ``probe_step`` and
``rewrite_step`` run the other child modes that make synthetic files and report their B-rep facts; ``surface_error``
says how far a mesh lies from the true surface.

Child side, ``python -P step_child.py <mode>``, the request as JSON on stdin (a command line holds only 32 kB, and a
``probe`` request carries a table per face), one JSON report written to ``request["report"]``:

- ``mesh``: read the STEP file, triangulate within the budget, write the cache with ``os.replace``.
- ``build``: make solids from a part list (see ``KINDS``) and write them as STEP.
- ``probe``: read a STEP file and report solids, volumes, vertices and surface samples.
- ``rewrite``: read a STEP file and write it again.
- ``surface``: triangulate at each given setting and report how far the mesh lies from the true surface.
- ``load``: no OCP; the cache read as the first call of a new process, standing in for a restarted parent.

Exit codes: 0 done, 2 the file was refused (the reason is the last line of stderr), 3 usage. OCC prints to stdout, so
stdout goes to the null device and carries nothing.

Cache file ``<sha256 of the STEP file>-<settings key>.npz``, uncompressed. ``vertices`` are f8 mm in the file frame,
because f4 cannot hold 1e-6 mm at +-500 mm. ``normals`` are f4 and ``triangles`` i4. ``part_ranges`` holds a triangle
range [start, stop) per solid, with faces outside any solid as one last range. Vertices are not merged across faces, so
normals stay sharp at face edges. ``header`` is JSON with the version, the sha256, the settings key and what the
triangulation really used. A damaged or mismatched file counts as a miss, is removed and gets rebuilt; the zip CRC
catches changed bytes while the arrays are read.

Triangle budget: level ``k`` uses ``linear_mm * 2**k`` and ``min(angular_rad * 1.5**k, 1.0)``, both growing together.
The first try is at about 1 mm whatever was asked for, so it is cheap on any file. From there the child goes straight to
the finest level predicted to fit, taking the count to double per level, and predicts again from what it finds. The
result stays within the budget and, unless level 0 is reached, normally at half of it or more; it can be fewer when the
count grows more slowly than that. The triangulation is cleaned before each level, so the result depends only on the
final level and not on the way there.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

CACHE_VERSION = 1
STEP_SUFFIXES = (".step", ".stp")
EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 2, 3

LEVEL_LINEAR = 2.0
LEVEL_ANGULAR = 1.5
ANGULAR_CAP_RAD = 1.0
FIRST_LINEAR_MM = 1.0
LEVEL_GROWTH = (
    2.0  # triangles per level once the deflection decides them: a curved surface's count goes as 1 / deflection
)
MAX_LEVEL = 16

SURFACE_SAMPLES = 3  # per face, per parameter direction
_CHILD_FILE = str(Path(__file__).resolve())


class StepImportError(RuntimeError):
    """The child refused the file, died or ran out of time; the message says which."""


class CacheInvalid(ValueError):
    """A cache file is damaged or belongs to another STEP file or setting."""


class _Refused(Exception):
    """Child side: this file cannot be used, for the reason given."""


@dataclass(frozen=True)
class MeshSettings:
    """Requested triangulation. ``threads`` is not here: the cache key must not depend on it, which E8 checks."""

    linear_mm: float = 0.02
    angular_rad: float = 0.2
    budget: int = 800_000

    def key(self) -> str:
        text = json.dumps({**asdict(self), "cache_version": CACHE_VERSION}, sort_keys=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


@dataclass(frozen=True, eq=False)
class StepMesh:
    """Triangle mesh of one STEP file. ``source`` is ``"cache"`` or ``"child"``; ``report`` is the child's report."""

    vertices: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    part_ranges: np.ndarray
    header: dict[str, Any]
    source: str = "cache"
    report: dict[str, Any] = field(default_factory=dict)


# ---- parent side --------------------------------------------------------------


def ocp_in_process() -> list[str]:
    """Evidence that this process loaded OCP: module names and mapped binaries. Empty means free of OCP."""
    import psutil

    found = sorted(name for name in sys.modules if name == "OCP" or name.startswith("OCP."))[:3]
    for region in psutil.Process().memory_maps():
        name = Path(region.path).name.lower()
        if name.startswith("ocp.") and name.endswith(".pyd"):
            found.append(region.path)
    return found


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def cache_file(cache_dir: str | Path, sha256: str, settings: MeshSettings) -> Path:
    return Path(cache_dir) / f"{sha256}-{settings.key()}.npz"


def read_cache(target: Path, sha256: str, settings: MeshSettings) -> StepMesh:
    """The mesh in ``target``; raises ``CacheInvalid`` with the reason, ``FileNotFoundError`` when there is no file."""
    try:
        # Our own handle: np.load failing on a damaged file leaves its own open, and Windows then cannot remove it.
        with open(target, "rb") as fh, np.load(fh, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            arrays = {name: data[name] for name in ("vertices", "normals", "triangles", "part_ranges")}
    except FileNotFoundError:
        raise
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise CacheInvalid(f"unreadable: {error!r}") from error
    for name, expected in (("version", CACHE_VERSION), ("step_sha256", sha256), ("settings_key", settings.key())):
        if header.get(name) != expected:
            raise CacheInvalid(f"header {name} is {header.get(name)!r}, expected {expected!r}")
    vertices, triangles, ranges = arrays["vertices"], arrays["triangles"], arrays["part_ranges"]
    n_vertices, n_triangles = len(vertices), len(triangles)
    if vertices.shape != (n_vertices, 3) or arrays["normals"].shape != (n_vertices, 3):
        raise CacheInvalid(f"vertex arrays have shapes {vertices.shape} and {arrays['normals'].shape}")
    if triangles.shape != (n_triangles, 3) or (
        n_triangles and not 0 <= triangles.min() <= triangles.max() < n_vertices
    ):
        raise CacheInvalid("triangle indices are out of range")
    if ranges.ndim != 2 or (len(ranges) and (ranges[0, 0] != 0 or ranges[-1, 1] != n_triangles)):
        raise CacheInvalid(f"part ranges {ranges.shape} do not cover {n_triangles} triangles")
    for array in arrays.values():
        array.setflags(write=False)
    return StepMesh(vertices, arrays["normals"], triangles, ranges, header)


def _hit_or_none(target: Path, sha256: str, settings: MeshSettings) -> StepMesh | None:
    """A file that fails ``read_cache`` is removed and counts as a miss."""
    try:
        return read_cache(target, sha256, settings)
    except FileNotFoundError:
        return None
    except CacheInvalid:
        with contextlib.suppress(OSError):  # a scanner may hold it for a moment; the rebuild's os.replace overwrites it
            target.unlink(missing_ok=True)
        return None


def load_cached(step: str | Path, cache_dir: str | Path, settings: MeshSettings) -> StepMesh | None:
    """The cached mesh of ``step``, or ``None`` on a miss."""
    sha256 = file_sha256(step)
    return _hit_or_none(cache_file(cache_dir, sha256, settings), sha256, settings)


def _child_command() -> tuple[list[str], dict[str, str]]:
    """Command and environment of a child. In a Windows venv ``sys.executable`` is a launcher that would start the real
    interpreter as its own child, and killing the launcher would leave that one alive. So start the base interpreter
    with ``__PYVENV_LAUNCHER__``, as ``multiprocessing`` does: then ``Popen.pid`` is the process that does the work."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    executable = sys.executable
    base = getattr(sys, "_base_executable", executable)
    if sys.platform == "win32" and os.path.normcase(base) != os.path.normcase(executable):
        env["__PYVENV_LAUNCHER__"] = executable
        executable = base
    return [executable, "-P", _CHILD_FILE], env


def _spawn(mode: str) -> subprocess.Popen:
    command, env = _child_command()
    return subprocess.Popen(
        [*command, mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _read_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(eq=False)
class MeshJob:
    """A running ``mesh`` child with the names of its temporary files."""

    process: subprocess.Popen
    target: Path
    tmp: Path
    report_path: Path

    def wait(self, timeout_s: float) -> dict[str, Any]:
        """The child's report once it has finished; raises ``StepImportError`` if it failed or ran out of time."""
        try:
            _, stderr = self.process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as error:
            self.close()
            raise StepImportError(f"STEP child still running after {timeout_s} s; killed") from error
        if self.process.returncode != EXIT_OK:
            lines = stderr.strip().splitlines()
            reason = lines[-1] if lines else "no message"
            raise StepImportError(f"STEP child exit code {self.process.returncode}: {reason}")
        return _read_report(self.report_path)

    def close(self) -> None:
        """Kill the child if it still runs and remove its temporary files. A finished cache file stays."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.communicate()
        self.tmp.unlink(missing_ok=True)
        self.report_path.unlink(missing_ok=True)


def start_mesh_child(
    step: str | Path,
    sha256: str,
    cache_dir: str | Path,
    settings: MeshSettings,
    *,
    threads: int = 1,
    plant: dict[str, Any] | None = None,
) -> MeshJob:
    """Start the ``mesh`` child. ``plant`` asks it for a defect or a delay, for negative controls only."""
    target = cache_file(cache_dir, sha256, settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex  # shorter than the final name, so that a deep folder fails on neither or on the final name
    tmp = target.with_name(f"{token}.tmp")
    report_path = target.with_name(f"{token}.json")
    request = {
        "step": str(step),
        "step_sha256": sha256,
        "target": str(target),
        "tmp": str(tmp),
        "report": str(report_path),
        "settings": asdict(settings),
        "settings_key": settings.key(),
        "threads": threads,
        "spawn_epoch": time.time(),
        "plant": plant or {},
    }
    process = _spawn("mesh")
    with contextlib.suppress(OSError):  # a child that died at once is reported by wait()
        process.stdin.write(json.dumps(request))
        process.stdin.close()
    return MeshJob(process, target, tmp, report_path)


def import_step(
    step: str | Path,
    cache_dir: str | Path,
    settings: MeshSettings,
    *,
    threads: int = 1,
    timeout_s: float = 600.0,
    plant: dict[str, Any] | None = None,
) -> StepMesh:
    """The mesh of ``step``, from the cache if possible, otherwise through a child. Never imports OCP here."""
    step = Path(step)
    if step.suffix.lower() not in STEP_SUFFIXES:
        raise StepImportError(f"not a STEP file (.step, .stp): {step.name}")
    if not step.is_file():
        raise StepImportError(f"no such file: {step}")
    sha256 = file_sha256(step)
    cached = _hit_or_none(cache_file(cache_dir, sha256, settings), sha256, settings)
    if cached is not None:
        return cached
    job = start_mesh_child(step, sha256, cache_dir, settings, threads=threads, plant=plant)
    try:
        report = job.wait(timeout_s)
    finally:
        job.close()
    try:
        mesh = read_cache(job.target, sha256, settings)
    except (FileNotFoundError, CacheInvalid) as error:
        raise StepImportError(f"the child finished but its cache cannot be read: {error!r}") from error
    return StepMesh(mesh.vertices, mesh.normals, mesh.triangles, mesh.part_ranges, mesh.header, "child", report)


def _run_child(mode: str, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Run a child to its end and return its report. The report goes to the temp folder, never beside a user's file."""
    handle, name = tempfile.mkstemp(prefix=f"optray-step-{mode}-", suffix=".json")
    os.close(handle)
    report_path = Path(name)
    try:
        process = _spawn(mode)
        try:
            _, stderr = process.communicate(json.dumps({**request, "report": str(report_path)}), timeout=timeout_s)
        except subprocess.TimeoutExpired as error:
            process.kill()
            process.communicate()
            raise StepImportError(f"{mode} child still running after {timeout_s} s; killed") from error
        if process.returncode != EXIT_OK:
            lines = stderr.strip().splitlines()
            reason = lines[-1] if lines else "no message"
            raise StepImportError(f"{mode} child exit code {process.returncode}: {reason}")
        return _read_report(report_path)
    finally:
        report_path.unlink(missing_ok=True)


def build_step(
    parts: list[dict[str, Any]],
    out: str | Path,
    *,
    unit: str = "MM",
    assembly: bool = False,
    facts: bool = True,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Make ``parts`` (see ``KINDS``) and write them to ``out``. Parts with the same kind and params share one shape, as
    an assembly's repeated screws do; ``assembly`` writes such a file as a product structure. The report holds the B-rep
    facts before writing, unless ``facts`` is false: measuring exact bounds takes far longer than building."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    request = {"parts": parts, "out": str(out), "unit": unit, "assembly": assembly, "facts": facts}
    return _run_child("build", request, timeout_s)


def probe_step(step: str | Path, *, uv_from: dict[str, Any] | None = None, timeout_s: float = 600.0) -> dict[str, Any]:
    """B-rep facts of a file. ``uv_from``: an earlier report whose surface parameters to sample at, so that a change in
    the surfaces shows and a change in the parameter bounds does not."""
    uv = None if uv_from is None else uv_from["face_uv"]
    return _run_child("probe", {"step": str(step), "uv": uv}, timeout_s)


def rewrite_step(step: str | Path, out: str | Path, *, unit: str = "MM", timeout_s: float = 600.0) -> dict[str, Any]:
    """Read ``step`` and write it again as ``out``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return _run_child("rewrite", {"step": str(step), "out": str(out), "unit": unit}, timeout_s)


def surface_error(
    step: str | Path,
    settings: list[MeshSettings],
    *,
    points: int = 12_000,
    plant: dict[str, Any] | None = None,
    with_points: bool = False,
    timeout_s: float = 600.0,
) -> list[dict[str, Any]]:
    """How far the mesh of each setting lies from the true surface, one row per setting. Each setting goes through the
    budget as a real import does. ``points`` is the sample size: a helical face costs about 600 us per point."""
    request = {
        "step": str(step),
        "settings": [asdict(item) for item in settings],
        "points": points,
        "plant": plant or {},
        "with_points": with_points,
    }
    return _run_child("surface", request, timeout_s)["rows"]


def load_in_fresh_process(step: str | Path, cache_dir: str | Path, settings: MeshSettings) -> dict[str, Any]:
    """``load_cached`` as the first call of a new process that has numpy loaded: an app restart, not a warm repeat."""
    request = {"step": str(step), "cache_dir": str(cache_dir), "settings": asdict(settings)}
    return _run_child("load", request, 60.0)


# ---- child side: OCP ----------------------------------------------------------


_OCP_NAMES = {
    "BRep": "BRep_Builder BRep_Tool",
    "BRepAdaptor": "BRepAdaptor_Surface",
    "BRepBndLib": "BRepBndLib",
    "BRepBuilderAPI": "BRepBuilderAPI_MakeEdge BRepBuilderAPI_MakeFace BRepBuilderAPI_MakeWire "
    "BRepBuilderAPI_Transform",
    "BRepGProp": "BRepGProp",
    "BRepLib": "BRepLib",
    "BRepMesh": "BRepMesh_IncrementalMesh",
    "BRepOffsetAPI": "BRepOffsetAPI_MakePipeShell",
    "BRepPrimAPI": "BRepPrimAPI_MakeBox BRepPrimAPI_MakeCone BRepPrimAPI_MakeCylinder BRepPrimAPI_MakePrism "
    "BRepPrimAPI_MakeRevol BRepPrimAPI_MakeSphere BRepPrimAPI_MakeTorus",
    "BRepTools": "BRepTools",
    "Bnd": "Bnd_Box",
    "GC": "GC_MakeArcOfCircle",
    "Geom": "Geom_CylindricalSurface",
    "Geom2d": "Geom2d_Line",
    "GProp": "GProp_GProps",
    "GeomAPI": "GeomAPI_ProjectPointOnSurf",
    "gp": "gp_Ax1 gp_Ax2 gp_Ax3 gp_Circ gp_Dir gp_Dir2d gp_Pnt gp_Pnt2d gp_Trsf gp_Vec",
    "IFSelect": "IFSelect_RetDone",
    "Interface": "Interface_Static",
    "OCP.collections": "IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher Sequence_TCollection_AsciiString",
    "OSD": "OSD_ThreadPool",
    "STEPControl": "STEPControl_AsIs STEPControl_Reader STEPControl_Writer",
    "TopAbs": "TopAbs_FACE TopAbs_REVERSED TopAbs_SOLID TopAbs_VERTEX",
    "TopExp": "TopExp TopExp_Explorer",
    "TopLoc": "TopLoc_Location",
    "TopoDS": "TopoDS TopoDS_Compound",
}


@functools.lru_cache(maxsize=1)
def _ocp() -> types.SimpleNamespace:
    """Everything the child uses from OCP. The parent never calls this."""
    import OCP  # a plain statement on purpose: the import isolation test reads the AST

    found: dict[str, Any] = {"version": OCP.__version__}
    for module, names in _OCP_NAMES.items():
        loaded = importlib.import_module(f"OCP.{module}")
        found.update({name: getattr(loaded, name) for name in names.split()})
    return types.SimpleNamespace(**found)


def _explore(shape: Any, kind: Any, avoid: Any = None) -> list[Any]:
    ocp = _ocp()
    explorer = ocp.TopExp_Explorer(shape, kind) if avoid is None else ocp.TopExp_Explorer(shape, kind, avoid)
    found = []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def _read_step(path: str) -> tuple[Any, list[str]]:
    ocp = _ocp()
    reader = ocp.STEPControl_Reader()
    if reader.ReadFile(path) != ocp.IFSelect_RetDone:
        raise _Refused(f"not a readable STEP file: {path}")
    if reader.TransferRoots() < 1:
        raise _Refused(f"no shape to transfer in: {path}")
    shape = reader.OneShape()
    if shape.IsNull() or not _explore(shape, ocp.TopAbs_FACE):
        raise _Refused(f"no faces in: {path}")
    lengths, angles, solid_angles = (ocp.Sequence_TCollection_AsciiString() for _ in range(3))
    reader.FileUnits(lengths, angles, solid_angles)
    return shape, [lengths.Value(i).ToCString() for i in range(1, lengths.Length() + 1)]


def _write_step(shape: Any, path: str, unit: str, assembly: bool = False) -> None:
    ocp = _ocp()
    writer = ocp.STEPControl_Writer()  # creating it registers the parameters; their values then outlive the writer
    if not ocp.Interface_Static.SetCVal_s("write.step.unit", unit):
        raise _Refused(f"unit {unit!r} refused")
    if not ocp.Interface_Static.SetIVal_s("write.step.assembly", 1 if assembly else 0):
        raise _Refused("write.step.assembly refused")
    if (
        writer.Transfer(shape, ocp.STEPControl_AsIs) != ocp.IFSelect_RetDone
        or writer.Write(path) != ocp.IFSelect_RetDone
    ):
        raise _Refused(f"could not write {path}")


# ---- child side: triangulation ------------------------------------------------


def level_deflection(settings: MeshSettings, level: int) -> tuple[float, float]:
    """(linear mm, angular rad) of a budget level."""
    return (
        settings.linear_mm * LEVEL_LINEAR**level,
        min(settings.angular_rad * LEVEL_ANGULAR**level, max(ANGULAR_CAP_RAD, settings.angular_rad)),
    )


def _triangle_count(faces: list[Any]) -> int:
    ocp = _ocp()
    total = 0
    for face in faces:
        triangulation = ocp.BRep_Tool.Triangulation_s(face, ocp.TopLoc_Location())
        if triangulation is not None:
            total += triangulation.NbTriangles()
    return total


def first_level(settings: MeshSettings) -> int:
    """The level whose linear deflection first reaches ``FIRST_LINEAR_MM``."""
    if settings.linear_mm >= FIRST_LINEAR_MM:
        return 0
    return min(MAX_LEVEL, math.ceil(math.log(FIRST_LINEAR_MM / settings.linear_mm, LEVEL_LINEAR)))


def next_finer_level(level: int, count: int, budget: int) -> int:
    """The finest level below ``level`` predicted to fit, or ``level`` itself when none is."""
    while level > 0 and count * LEVEL_GROWTH <= budget:
        level -= 1
        count *= LEVEL_GROWTH
    return level


def walk_levels(start: int, budget: int, mesh_at: Callable[[int], int]) -> int:
    """The level to keep, trying levels from ``start`` with ``mesh_at(level) -> triangles``. The last call is always at
    the level returned, so the shape is left holding that triangulation. Only coarser when ``start`` is over budget."""
    level, count = start, mesh_at(start)
    if count > budget:
        while count > budget and level < MAX_LEVEL:
            level += 1
            count = mesh_at(level)
        return level
    while (finer := next_finer_level(level, count, budget)) != level:
        finer_count = mesh_at(finer)
        if finer_count <= budget:
            level, count = finer, finer_count
            continue
        # It grew faster than predicted: the finest level between that fits, and the last one tried always does.
        for back in range(finer + 1, level + 1):
            if mesh_at(back) <= budget:
                return back
    return level


def _mesh_within_budget(shape: Any, faces: list[Any], settings: MeshSettings, threads: int) -> dict[str, Any]:
    """Leave on ``shape`` the triangulation of the level ``walk_levels`` keeps; see the module docstring."""
    ocp = _ocp()
    counts: dict[int, int] = {}

    def mesh_at(level: int) -> int:
        linear, angular = level_deflection(settings, level)
        ocp.BRepTools.Clean_s(shape)
        ocp.BRepMesh_IncrementalMesh(shape, linear, False, angular, threads > 1)
        counts[level] = _triangle_count(faces)
        return counts[level]

    level = walk_levels(first_level(settings), settings.budget, mesh_at)
    linear, angular = level_deflection(settings, level)
    return {
        "level": level,
        "linear_mm_used": linear,
        "angular_rad_used": angular,
        "level_counts": {str(k): v for k, v in counts.items()},
        "budget_met": counts[level] <= settings.budget,
    }


def _location_matrix(location: Any) -> np.ndarray:
    """A location as a 3 x 4 matrix."""
    trsf = location.Transformation()
    return np.array([[trsf.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])


def _face_arrays(face: Any, plant: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """(nodes in the file frame, triangles wound outward) of one face, ``None`` if it has no triangulation."""
    ocp = _ocp()
    location = ocp.TopLoc_Location()
    triangulation = ocp.BRep_Tool.Triangulation_s(face, location)
    if triangulation is None or triangulation.NbTriangles() == 0:
        return None
    n_nodes, n_triangles = triangulation.NbNodes(), triangulation.NbTriangles()
    node_at, triangle_at = triangulation.Node, triangulation.Triangle
    coords = chain.from_iterable(node_at(i).Coord() for i in range(1, n_nodes + 1))
    nodes = np.fromiter(coords, dtype=np.float64, count=3 * n_nodes).reshape(n_nodes, 3)
    corners = chain.from_iterable(triangle_at(i).Get() for i in range(1, n_triangles + 1))
    triangles = np.fromiter(corners, dtype=np.int32, count=3 * n_triangles).reshape(n_triangles, 3) - 1
    mirrored = False
    if not location.IsIdentity() and not plant.get("no_location"):
        matrix = _location_matrix(location)
        nodes = nodes @ matrix[:, :3].T + matrix[:, 3]
        mirrored = bool(np.linalg.det(matrix[:, :3]) < 0.0)
    reversed_face = face.Orientation() == ocp.TopAbs_REVERSED and not plant.get("no_reverse")
    if reversed_face != mirrored:
        triangles = triangles[:, [0, 2, 1]]
    return nodes, triangles


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted unit normals per vertex, f4."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    flat = triangles.ravel()
    summed = np.stack(
        [np.bincount(flat, weights=np.repeat(cross[:, axis], 3), minlength=len(vertices)) for axis in range(3)], axis=1
    )
    lengths = np.linalg.norm(summed, axis=1, keepdims=True)
    return (summed / np.where(lengths > 0.0, lengths, 1.0)).astype(np.float32)


def _collect(shape: Any, plant: dict[str, Any]) -> tuple[dict[str, np.ndarray], int]:
    """The arrays of the cache file and how many faces had no triangulation."""
    ocp = _ocp()
    groups = [_explore(solid, ocp.TopAbs_FACE) for solid in _explore(shape, ocp.TopAbs_SOLID)]
    free = _explore(shape, ocp.TopAbs_FACE, ocp.TopAbs_SOLID)
    if free:
        groups.append(free)
    node_blocks, triangle_blocks, ranges = [], [], []
    node_offset = triangle_offset = unmeshed = 0
    for group in groups:
        start = triangle_offset
        for shape_face in group:
            arrays = _face_arrays(ocp.TopoDS.Face(shape_face), plant)
            if arrays is None:
                unmeshed += 1
                continue
            nodes, triangles = arrays
            node_blocks.append(nodes)
            triangle_blocks.append(triangles + node_offset)
            node_offset += len(nodes)
            triangle_offset += len(triangles)
        ranges.append((start, triangle_offset))
    vertices = np.concatenate(node_blocks) if node_blocks else np.zeros((0, 3))
    triangles = np.concatenate(triangle_blocks) if triangle_blocks else np.zeros((0, 3), dtype=np.int32)
    return {
        "vertices": vertices,
        "normals": vertex_normals(vertices, triangles),
        "triangles": triangles,
        "part_ranges": np.array(ranges, dtype=np.int64).reshape(-1, 2),
    }, unmeshed


def _save_cache(tmp: str, target: str, arrays: dict[str, np.ndarray], header: dict[str, Any]) -> None:
    with open(tmp, "wb") as fh:
        np.savez(fh, header=np.array(json.dumps(header, sort_keys=True)), **arrays)
    os.replace(tmp, target)


def _process_use() -> dict[str, Any]:
    """Peak memory, CPU seconds and the package binaries the process has mapped; empty without psutil (a dev tool).
    Windows may name a mapped file by another hard link, in another venv, so this looks for ``site-packages`` and not
    ``sys.prefix``."""
    try:
        import psutil
    except ImportError:
        return {"peak_memory_mb": None, "cpu_s": None, "binaries": []}
    process = psutil.Process()
    info = process.memory_info()
    times = process.cpu_times()
    paths = {region.path for region in process.memory_maps()}
    binaries = sorted(p for p in paths if "site-packages" in p.lower() and p.lower().endswith((".pyd", ".dll")))
    return {
        "peak_memory_mb": getattr(info, "peak_wset", info.rss) / 2**20,
        "cpu_s": times.user + times.system,
        "binaries": binaries,
    }


def _mode_mesh(request: dict[str, Any]) -> dict[str, Any]:
    plant = request["plant"]
    phases = {"spawn_to_main_s": time.time() - request["spawn_epoch"]}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        phases[name] = now - clock
        clock = now

    ocp = _ocp()
    lap("import_ocp_s")
    threads = int(request["threads"])
    if threads > 1:
        ocp.OSD_ThreadPool.DefaultPool_s(threads)
    shape, unit_names = _read_step(request["step"])
    lap("read_transfer_s")
    faces = [ocp.TopoDS.Face(face) for face in _explore(shape, ocp.TopAbs_FACE)]
    settings = MeshSettings(**request["settings"])
    used = _mesh_within_budget(shape, faces, settings, threads)
    lap("triangulate_s")
    arrays, unmeshed = _collect(shape, plant)
    lap("collect_s")
    if plant.get("delay_s"):
        time.sleep(float(plant["delay_s"]))
    if plant.get("crash_during_save"):
        with open(request["tmp"], "wb") as fh:
            fh.write(b"PK\x03\x04 cut short")
            fh.flush()
        os._exit(9)
    header = {
        "version": CACHE_VERSION,
        "step_sha256": request["step_sha256"],
        "settings_key": request["settings_key"],
        "settings": request["settings"],
        "unit_names": unit_names,
        "faces": len(faces),
        "faces_unmeshed": unmeshed,
        **used,
    }
    _save_cache(request["tmp"], request["target"], arrays, header)
    lap("save_s")
    return {
        "pid": os.getpid(),
        "ocp_loaded": "OCP" in sys.modules,
        "ocp_version": ocp.version,
        "threads": threads,
        "pool_threads": ocp.OSD_ThreadPool.DefaultPool_s(threads).NbThreads() if threads > 1 else 1,
        "phases": phases,
        **_process_use(),
        "array_sha256": {name: hashlib.sha256(array.tobytes()).hexdigest() for name, array in arrays.items()},
        "triangles": len(arrays["triangles"]),
        "vertices": len(arrays["vertices"]),
        **used,
    }


# ---- child side: synthetic parts ----------------------------------------------


def _trsf(matrix: list[list[float]]) -> Any:
    trsf = _ocp().gp_Trsf()
    trsf.SetValues(*matrix[0], *matrix[1], *matrix[2])
    return trsf


def _make_box(p: dict[str, float]) -> list[Any]:
    return [_ocp().BRepPrimAPI_MakeBox(p["a"], p["b"], p["c"]).Shape()]


def _make_cylinder(p: dict[str, float]) -> list[Any]:
    return [_ocp().BRepPrimAPI_MakeCylinder(p["r"], p["h"]).Shape()]


def _make_cone(p: dict[str, float]) -> list[Any]:
    return [_ocp().BRepPrimAPI_MakeCone(p["r1"], p["r2"], p["h"]).Shape()]


def _make_sphere(p: dict[str, float]) -> list[Any]:
    return [_ocp().BRepPrimAPI_MakeSphere(p["r"]).Shape()]


def _make_torus(p: dict[str, float]) -> list[Any]:
    return [_ocp().BRepPrimAPI_MakeTorus(p["major"], p["minor"]).Shape()]


def _rectangle(w: float, d: float) -> Any:
    ocp = _ocp()
    corners = [ocp.gp_Pnt(0.0, 0.0, 0.0), ocp.gp_Pnt(w, 0.0, 0.0), ocp.gp_Pnt(w, d, 0.0), ocp.gp_Pnt(0.0, d, 0.0)]
    wire = ocp.BRepBuilderAPI_MakeWire()
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        wire.Add(ocp.BRepBuilderAPI_MakeEdge(a, b).Edge())
    return wire.Wire()


def _make_sheet(p: dict[str, float]) -> list[Any]:
    """A bare rectangular face outside any solid: the surface bodies some vendor files hold."""
    return [_ocp().BRepBuilderAPI_MakeFace(_rectangle(p["w"], p["d"]), True).Face()]


def _make_plate(p: dict[str, float]) -> list[Any]:
    """Plate [0, w] x [0, d] x [0, t] with a centred grid of round through holes: planes and cylinders."""
    ocp = _ocp()
    w, d, t, r, pitch = p["w"], p["d"], p["t"], p["r"], p["pitch"]
    face = ocp.BRepBuilderAPI_MakeFace(_rectangle(w, d), True)
    for x, y in plate_hole_centres(p):
        axis = ocp.gp_Ax2(ocp.gp_Pnt(x, y, 0.0), ocp.gp_Dir(0.0, 0.0, 1.0), ocp.gp_Dir(1.0, 0.0, 0.0))
        edge = ocp.BRepBuilderAPI_MakeEdge(ocp.gp_Circ(axis, r)).Edge()
        hole = ocp.BRepBuilderAPI_MakeWire(edge).Wire()
        face.Add(ocp.TopoDS.Wire(hole.Reversed()))
    assert pitch > 2.0 * r
    return [ocp.BRepPrimAPI_MakePrism(face.Face(), ocp.gp_Vec(0.0, 0.0, t)).Shape()]


def plate_hole_centres(p: dict[str, float]) -> list[tuple[float, float]]:
    nx, ny = int(p["nx"]), int(p["ny"])
    x0, y0 = (p["w"] - (nx - 1) * p["pitch"]) / 2.0, (p["d"] - (ny - 1) * p["pitch"]) / 2.0
    return [(x0 + i * p["pitch"], y0 + j * p["pitch"]) for i in range(nx) for j in range(ny)]


def _make_knob(p: dict[str, float]) -> list[Any]:
    """Stepped body of revolution about z: planes, cylinders, cones (chamfers), tori (fillets) and a spherical cap."""
    ocp = _ocp()
    profile = ocp.BRepBuilderAPI_MakeWire()

    def line(a: tuple[float, float], b: tuple[float, float]) -> None:
        profile.Add(ocp.BRepBuilderAPI_MakeEdge(ocp.gp_Pnt(a[0], 0.0, a[1]), ocp.gp_Pnt(b[0], 0.0, b[1])).Edge())

    def arc(a: tuple[float, float], mid: tuple[float, float], b: tuple[float, float]) -> None:
        curve = ocp.GC_MakeArcOfCircle(
            ocp.gp_Pnt(a[0], 0.0, a[1]), ocp.gp_Pnt(mid[0], 0.0, mid[1]), ocp.gp_Pnt(b[0], 0.0, b[1])
        ).Value()
        profile.Add(ocp.BRepBuilderAPI_MakeEdge(curve).Edge())

    radius, height, chamfer, fillet, step = p["r"], p["h"], p["chamfer"], p["fillet"], p["dr"]
    z = 0.0
    line((0.0, 0.0), (radius, 0.0))
    for _ in range(int(p["steps"])):
        line((radius, z), (radius, z + height))
        z += height
        line((radius, z), (radius - chamfer, z + chamfer))
        z += chamfer
        radius -= chamfer
        next_radius = radius - step
        line((radius, z), (next_radius + fillet, z))
        centre = (next_radius + fillet, z + fillet)
        arc(
            (next_radius + fillet, z),
            (centre[0] - fillet * math.sqrt(0.5), centre[1] - fillet * math.sqrt(0.5)),
            (next_radius, z + fillet),
        )
        z += fillet
        radius = next_radius
    sink = radius  # the cap's centre lies on the axis, this far below the rim: a sphere of radius sink * sqrt(2)
    rho = math.hypot(radius, sink)
    middle = math.radians(67.5)
    arc((radius, z), (rho * math.cos(middle), z - sink + rho * math.sin(middle)), (0.0, z - sink + rho))
    line((0.0, z - sink + rho), (0.0, 0.0))
    face = ocp.BRepBuilderAPI_MakeFace(profile.Wire(), True).Face()
    axis = ocp.gp_Ax1(ocp.gp_Pnt(0.0, 0.0, 0.0), ocp.gp_Dir(0.0, 0.0, 1.0))
    return [ocp.BRepPrimAPI_MakeRevol(face, axis, 2.0 * math.pi).Shape()]


def _make_screw(p: dict[str, float]) -> list[Any]:
    """A core cylinder and a separate helical thread swept along it: B-spline faces, the mesher's hard case."""
    ocp = _ocp()
    radius, pitch, turns, depth = p["r"], p["pitch"], p["turns"], p["depth"]
    frame = ocp.gp_Ax3(ocp.gp_Pnt(0.0, 0.0, 0.0), ocp.gp_Dir(0.0, 0.0, 1.0), ocp.gp_Dir(1.0, 0.0, 0.0))
    surface = ocp.Geom_CylindricalSurface(frame, radius)
    du, dv = 2.0 * math.pi, pitch
    length = turns * math.hypot(du, dv)
    line = ocp.Geom2d_Line(ocp.gp_Pnt2d(0.0, 0.0), ocp.gp_Dir2d(du, dv))
    edge = ocp.BRepBuilderAPI_MakeEdge(line, surface, 0.0, length).Edge()
    ocp.BRepLib.BuildCurves3d_s(edge)
    spine = ocp.BRepBuilderAPI_MakeWire(edge).Wire()
    half = 0.45 * pitch
    corners = [(radius, -half), (radius + depth, 0.0), (radius, half)]
    wire = ocp.BRepBuilderAPI_MakeWire()
    points = [ocp.gp_Pnt(x, 0.0, z) for x, z in corners]
    for a, b in zip(points, points[1:] + points[:1], strict=True):
        wire.Add(ocp.BRepBuilderAPI_MakeEdge(a, b).Edge())
    sweep = ocp.BRepOffsetAPI_MakePipeShell(spine)
    sweep.SetMode(ocp.gp_Dir(0.0, 0.0, 1.0))
    sweep.Add(wire.Wire())
    sweep.SetTolerance(1e-4, 1e-4, 1e-3)
    sweep.Build()
    if not sweep.IsDone() or not sweep.MakeSolid():
        raise _Refused("thread sweep failed")
    core = ocp.BRepPrimAPI_MakeCylinder(radius - 0.05, pitch * turns).Shape()
    return [core, sweep.Shape()]


KINDS = {
    "box": _make_box,
    "cylinder": _make_cylinder,
    "cone": _make_cone,
    "sphere": _make_sphere,
    "torus": _make_torus,
    "plate": _make_plate,
    "sheet": _make_sheet,
    "knob": _make_knob,
    "screw": _make_screw,
}


def _place(shape: Any, part: dict[str, Any]) -> Any:
    """Apply a part's 3 x 4 ``matrix``: ``"located"`` keeps it as a location, ``"baked"`` moves the geometry."""
    ocp = _ocp()
    trsf = _trsf(part["matrix"])
    if part.get("placement", "located") == "baked":
        return ocp.BRepBuilderAPI_Transform(shape, trsf, True).Shape()
    return shape.Located(ocp.TopLoc_Location(trsf))


def _facts(shape: Any, uv: list[list[float]] | None = None) -> dict[str, Any]:
    """Solids with volume, area, centroid, vertices and exact bounds, and surface samples in explorer order."""
    ocp = _ocp()
    solids = []
    for solid in _explore(shape, ocp.TopAbs_SOLID):
        volume, surface = ocp.GProp_GProps(), ocp.GProp_GProps()
        ocp.BRepGProp.VolumeProperties_s(solid, volume)
        ocp.BRepGProp.SurfaceProperties_s(solid, surface)
        centre = volume.CentreOfMass()
        vertex_map = ocp.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
        ocp.TopExp.MapShapes_s(solid, ocp.TopAbs_VERTEX, vertex_map)
        vertices = []
        for i in range(1, vertex_map.Extent() + 1):
            point = ocp.BRep_Tool.Pnt_s(ocp.TopoDS.Vertex(vertex_map.FindKey(i)))
            vertices.append([point.X(), point.Y(), point.Z()])
        box = ocp.Bnd_Box()
        ocp.BRepBndLib.AddOptimal_s(solid, box, False, False)
        low, high = box.CornerMin(), box.CornerMax()
        solids.append(
            {
                "volume": volume.Mass(),
                "area": surface.Mass(),
                "centroid": [centre.X(), centre.Y(), centre.Z()],
                "vertices": vertices,
                "aabb": [low.X(), low.Y(), low.Z(), high.X(), high.Y(), high.Z()],
                "faces": len(_explore(solid, ocp.TopAbs_FACE)),
            }
        )
    faces = [ocp.TopoDS.Face(face) for face in _explore(shape, ocp.TopAbs_FACE)]
    face_uv, samples = [], []
    same_faces = uv is not None and len(uv) == len(faces)
    for index, face in enumerate(faces):
        bounds = uv[index] if same_faces else list(ocp.BRepTools.UVBounds_s(face))
        surface_at = ocp.BRepAdaptor_Surface(face, False).Value
        u0, u1, v0, v1 = bounds
        grid = [(k + 0.5) / SURFACE_SAMPLES for k in range(SURFACE_SAMPLES)]
        points = [surface_at(u0 + a * (u1 - u0), v0 + b * (v1 - v0)) for a in grid for b in grid]
        samples.append([[p.X(), p.Y(), p.Z()] for p in points])
        face_uv.append(bounds)
    return {
        "n_solids": len(solids),
        "n_faces": len(faces),
        "solids": solids,
        "face_uv": face_uv,
        "face_samples": samples,
        "uv_reused": same_faces,
    }


def _mode_build(request: dict[str, Any]) -> dict[str, Any]:
    ocp = _ocp()
    compound = ocp.TopoDS_Compound()
    builder = ocp.BRep_Builder()
    builder.MakeCompound(compound)
    start = time.perf_counter()
    shapes: dict[str, list[Any]] = {}
    for part in request["parts"]:
        key = json.dumps([part["kind"], part["params"]], sort_keys=True)
        if key not in shapes:
            shapes[key] = KINDS[part["kind"]](part["params"])
        for shape in shapes[key]:
            builder.Add(compound, _place(shape, part))
    built = time.perf_counter()
    _write_step(compound, request["out"], request["unit"], request["assembly"])
    written = time.perf_counter()
    return {
        **(_facts(compound) if request["facts"] else {}),
        "build_s": built - start,
        "write_s": written - built,
        "ocp_version": ocp.version,
    }


def _mode_probe(request: dict[str, Any]) -> dict[str, Any]:
    shape, unit_names = _read_step(request["step"])
    return {**_facts(shape, request.get("uv")), "unit_names": unit_names}


def _mode_rewrite(request: dict[str, Any]) -> dict[str, Any]:
    shape, unit_names = _read_step(request["step"])
    _write_step(shape, request["out"], request["unit"])
    return {"unit_names": unit_names}


def _surface_sample(faces: list[Any], n_points: int, plant: dict[str, Any], with_points: bool) -> dict[str, Any]:
    """Distance from sampled triangle centres and edge midpoints to the surface of their own face, where the mesh leaves
    the surface most. The triangles are a fixed-seed sample of the whole file, so the maximum is a lower bound."""
    ocp = _ocp()
    meshed = []
    for face in faces:
        location = ocp.TopLoc_Location()
        meshed.append((ocp.BRep_Tool.Triangulation_s(face, location), location))
    counts = [0 if triangulation is None else triangulation.NbTriangles() for triangulation, _ in meshed]
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    picks = np.random.default_rng(0).choice(starts[-1], size=min(int(starts[-1]), n_points // 4), replace=False)
    picks.sort()
    moved = np.array([plant.get("offset_mm", 0.0), 0.0, 0.0])
    distances, sampled, failures = [], [], 0
    for index, face in enumerate(faces):
        chosen = (
            picks[np.searchsorted(picks, starts[index]) : np.searchsorted(picks, starts[index + 1])] - starts[index]
        )
        if not len(chosen):
            continue
        triangulation, location = meshed[index]
        matrix = _location_matrix(location)
        projector = ocp.GeomAPI_ProjectPointOnSurf()
        projector.Init(ocp.BRep_Tool.Surface_s(face), *ocp.BRepTools.UVBounds_s(face))
        for triangle in chosen:
            ids = triangulation.Triangle(int(triangle) + 1).Get()
            a, b, c = np.array([triangulation.Node(i).Coord() for i in ids]) @ matrix[:, :3].T + matrix[:, 3]
            for point in ((a + b + c) / 3.0, (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0):
                point = point + moved
                projector.Perform(ocp.gp_Pnt(*(float(x) for x in point)))
                if projector.NbPoints() == 0:
                    failures += 1
                    continue
                distances.append(projector.LowerDistance())
                sampled.append(point.tolist())
    found = np.array(distances)
    row: dict[str, Any] = {
        "points": len(found),
        "failures": failures,
        "max_mm": float(found.max()) if len(found) else None,
        "p99_mm": float(np.percentile(found, 99)) if len(found) else None,
        "rms_mm": float(np.sqrt(np.mean(found**2))) if len(found) else None,
    }
    if with_points:
        row.update(sample_points=sampled, sample_distances=distances)
    return row


def _mode_surface(request: dict[str, Any]) -> dict[str, Any]:
    ocp = _ocp()
    shape, _ = _read_step(request["step"])
    faces = [ocp.TopoDS.Face(face) for face in _explore(shape, ocp.TopAbs_FACE)]
    rows = []
    for item in request["settings"]:
        settings = MeshSettings(**item)
        used = _mesh_within_budget(shape, faces, settings, 1)
        sample = _surface_sample(faces, request["points"], request["plant"], request["with_points"])
        rows.append({**item, "triangles": _triangle_count(faces), **used, **sample})
    return {"rows": rows}


def _mode_load(request: dict[str, Any]) -> dict[str, Any]:
    """Not a worker: a stand-in for a restarted parent, so it stays free of OCP."""
    settings = MeshSettings(**request["settings"])
    start = time.perf_counter()
    mesh = load_cached(request["step"], request["cache_dir"], settings)
    elapsed = time.perf_counter() - start
    return {
        "load_s": elapsed,
        "hit": mesh is not None,
        "triangles": 0 if mesh is None else len(mesh.triangles),
        "ocp": ocp_in_process(),
    }


MODES = {
    "mesh": _mode_mesh,
    "build": _mode_build,
    "probe": _mode_probe,
    "rewrite": _mode_rewrite,
    "surface": _mode_surface,
    "load": _mode_load,
}


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in MODES:
        print(f"usage: step_child.py {'|'.join(MODES)}, with the request as JSON on stdin", file=sys.stderr)
        return EXIT_USAGE
    request = json.loads(sys.stdin.read())
    try:
        report = MODES[argv[0]](request)
    except _Refused as error:
        print(error, file=sys.stderr)
        return EXIT_REFUSED
    report_path = Path(request["report"])
    tmp = report_path.with_name(f"{report_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report), encoding="utf-8")
    os.replace(tmp, report_path)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
