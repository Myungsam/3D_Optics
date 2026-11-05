"""Shared harness of the optical-bench P0 experiments (plan lines 350-434, lane sheet row p0-harness).

Every script in ``scripts/bench_p0`` does ``import common`` first. Run scripts as
``uv run python scripts/bench_p0/<script>.py`` and tests as ``uv run pytest scripts/bench_p0/tests -n 1``.
Importing this module puts the repo root and ``scripts/bench_p0`` in front of ``sys.path``, so
``from tests._infra import locks``, ``from tests.data.bench_scenes import ...`` and ``from proto.x import ...`` work.
It does not import ``optray``, ``pygfx``, ``wgpu``, ``rendercanvas``, ``OCP`` or Qt, and ``env_info`` reads versions
from package metadata, so a parent process that must stay free of ``OCP`` can use all of it.

Skeleton of an experiment script (``import common`` sorts before ``proto`` and ``tests`` under ruff)::

    import common
    import numpy as np
    from proto.compose import compose

    def main() -> None:
        ckpt = common.checkpoint("E1x")
        cases = [{"w_mm": 1.0}, {"w_mm": 2.0}][: 1 if common.quick() else None]
        worst = 0.0
        with common.cpu_slots(2):  # any run longer than about 20 s
            for params in cases:
                value = ckpt.get(params)
                if value is None:
                    value = ckpt.put(params, measure(params))
                worst = max(worst, value)
        criteria = [common.Criterion("위치 오차", worst, 1e-9, "<=", case="최악", unit="mm")]
        common.write_result(
            "E1x",
            "합격" if all(c.passed for c in criteria) else "사용자 보고",
            "한 줄 요약",
            criteria,
            negative_controls=[{"name": "...", "expected": "...", "observed": "...", "ok": True}],
            checked_range={"w_mm": [1.0, 2.0]},
            params={"cases": cases},
        )

Results
    ``REPO``, ``RESULTS`` (``scripts/bench_p0/results``), ``ZMX_DIR``.

    ``Criterion(name, value, limit, op, case="", unit="", note="")``, frozen, with ``.passed`` and ``.to_dict()``.
    ``op`` is one of ``<= < >= > == abs<=``. ``value`` and ``limit`` are numbers (numpy scalars are converted), bools
    or strings: a string against a numeric limit never passes, ``Criterion("step_real_mount", "미검증", "검증", "==")``
    is the way to record something not measured. NaN never passes.

    ``write_result(exp, verdict, summary_ko, criteria, *, recovery, proposals, negative_controls, checked_range,
    timing, params, notes_ko)`` writes ``<exp>.json`` atomically (tmp + ``os.replace``, UTF-8, ``ensure_ascii=False``)
    and returns its path. It adds ``env`` and raises ``ValueError`` or ``TypeError`` instead of writing when:

    - ``verdict`` is not one of ``VERDICTS``: 합격, 복구, 사용자 보고, 미완료;
    - a criterion's ``value`` or ``limit`` is NaN or infinite, or a proposal value is;
    - 합격 has no criterion, a failed criterion, no negative control, a failed one, or no ``checked_range``;
    - 복구 has no ``recovery`` entry (failed criteria are allowed: the plan limit may fail while the recovery limit
      passes), no criterion, no negative control, a failed one, or no ``checked_range``;
    - ``timing`` lacks ``official``, or claims ``official`` without ``OPTRAY_BENCH_OFFICIAL=1``;
    - the JSON would exceed ``MAX_JSON_BYTES`` (put per-case tables in ``write_detail``);
    - something in the data is not JSON data. numpy scalars and arrays, tuples and paths are converted; complex numbers,
      sets and objects are refused. NaN elsewhere (``params``, ``observed``) is stored as the string ``"NaN"``.

    A negative control is ``{"name", "expected", "observed", "ok"}`` with ``ok`` a bool. A checkpoint-resumed value
    shows up in ``env.checkpoints``. ``env.git_dirty`` is true when anything outside ``results/`` differs from the
    commit (untracked files too), so the final run comes from a committed script and leaves ``git_dirty`` false.

    ``write_detail(exp, detail)`` writes the sidecar ``<exp>.detail.json``. ``read_result(exp)`` returns the parsed
    result or ``None``: a re-run replaces the file, so a ``--timed`` run that must keep the accuracy criteria reads them
    first. ``result_path(exp)`` and ``results_dir()`` say where things go.

    **Quick runs never touch** ``RESULTS``: under ``OPTRAY_BENCH_QUICK=1`` everything goes to
    ``%LOCALAPPDATA%/optray/bench_p0/quick/<worktree>/``, so a smoke test cannot overwrite a real result. Use
    ``results_dir()`` rather than ``RESULTS`` to find a file. ``OPTRAY_BENCH_RESULTS_DIR`` overrides the folder in
    tests.

Environment
    ``env_info()``: git commit and dirty flag, Python, numpy, scipy, pygfx, wgpu, rendercanvas, cadquery-ocp versions,
    ``optray.__file__``, CPU, RAM, AC power or battery, and ``other_cpu()``. ``other_cpu(window_s=0.5, top=5)``: CPU use
    of every process outside this run (this process and its descendants), in percent of the whole machine, with the
    busiest ones named. It costs 3 to 4 s on this PC (about 750 processes), so call it around a section, not in a loop;
    ``write_result`` pays it once through ``env_info``.

CPU and GPU sharing
    ``with cpu_slots(n) as slots:`` (``n`` in 1..3, one per lane at a time) waits while perf is pending, takes
    ``locks.acquire_slots(n)``, holds ``keep_awake()`` and limits threads to ``n``: ``scipy.fft.set_workers``,
    ``optray.wave.fft.fft_threads_scope`` (the budget that really splits FFT work on this build, per calling thread) and
    both OpenBLAS pools (numpy's and scipy's, process-wide). Threads a ``Session`` starts keep the scheduler's own
    budget of 4 per lane. ``n = 1`` takes any free slot; ``n > 1`` needs slots 0..n-1 specifically, so two runs with
    ``n > 1`` never overlap and each competes with single-slot takers: prefer ``n = 1`` unless the run needs the speed.
    Under pytest, or in a child of a process holding slots, no slot is taken because the session or the parent already
    holds them, and the limit is ``min(n, held)``: 1 under ``pytest -n 1``.

    ``with gpu_exclusive():`` is ``locks.gpu_lock()`` + ``keep_awake()``, re-entrant. All GPU use goes inside it, in
    tests too. It also waits while perf is pending, unless slots are held: a waiting perf runner needs those slots.

    ``with keep_awake():`` is ``SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`` on Windows, restored on
    exit, a no-op elsewhere. It only stops idle sleep and changes no power setting.

    **Nesting order is timed_section > cpu_slots > gpu_exclusive, outermost first.** Any other nesting raises
    ``RuntimeError`` at once, in provisional runs too: in the official drain it would wait for a lock this process
    holds.

Timing
    ``timed_section(gpu=False)`` yields a ``TimedRecord``. Put the whole sample loop in one section and start the clock
    with ``rec.sample()``, which empties the FFT-layer caches first (what ``Session.close()`` does: a user's cold run)::

        with common.timed_section() as rec:
            with common.cpu_slots(3):  # real slots when provisional; a no-op inside an official section
                for _ in range(20):
                    with rec.sample():
                        run_once()
        common.write_result(..., timing=rec.timing(build_ms=...))

    With ``OPTRAY_BENCH_OFFICIAL=1`` (only the lead's drain, through ``run_all.py --timed``; lanes never set it) the
    section takes ``locks.acquire_perf_exclusive()``, plus ``gpu_lock`` for ``gpu=True``, and records ``official=True``,
    the power source and ``other_cpu()`` before and after. Inside it ``cpu_slots`` limits nothing, so the job runs its
    real thread budget of 4 + 4 (``engine/scheduler.py:84``). Otherwise it takes no lock and records ``official=False``:
    GPU work still goes inside ``gpu_exclusive()``, which is re-entrant for this reason. Call ``rec.timing()`` after the
    ``with`` block: it returns ``official``, ``samples_ms``, ``p95_ms``, ``max_ms``, ``median_ms`` and the hygiene
    fields for ``write_result``. Pass ``samples_ms=`` for clocks of your own (GPU frame times) and extra splits as
    keywords.

Checkpoints
    ``checkpoint(exp)`` returns the process's ``Checkpoint`` for ``exp``: ``.get(params, default=None)``,
    ``.put(params, value)`` (returns the value as a restart would read it back: lists, not arrays), ``params in ckpt``,
    ``.clear()``. ``params`` is any JSON-like key, hashed with ``param_hash`` (sha256 of canonical JSON, so key order
    and numpy vs Python scalars do not matter, ``1`` and ``1.0`` do). Values are appended to JSONL with fsync under
    ``%LOCALAPPDATA%/optray/bench_p0/ckpt/<worktree>/`` (``OPTRAY_BENCH_CKPT_DIR`` overrides the folder in tests). A
    line cut short by a crash is ignored and that case runs again. Each worktree has its own files so an independent
    verifier really recomputes, and quick and official runs have their own so they never feed a real result. The key
    does not see your code: when the code behind a value changes, put a ``rev`` in the params or call ``.clear()``.

Small helpers
    ``quick()``: ``OPTRAY_BENCH_QUICK=1``, the smallest useful grids for a smoke test. ``official()``:
    ``OPTRAY_BENCH_OFFICIAL=1``. ``zmx_path(name)``: ``tests/data/zmx/<name>`` matched case-insensitively by exact file
    name (with the extension), looking in that one folder only.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import operator
import os
import platform
import re
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

REPO = Path(__file__).resolve().parents[2]
BENCH_P0 = REPO / "scripts" / "bench_p0"
RESULTS = BENCH_P0 / "results"
ZMX_DIR = REPO / "tests" / "data" / "zmx"

# REPO first: ``tests`` must always be the repo's package, never the folder scripts/bench_p0/tests.
_first = [str(REPO), str(BENCH_P0)]
_first_norm = {os.path.normcase(p) for p in _first}
sys.path[:] = _first + [p for p in sys.path if os.path.normcase(p) not in _first_norm]

from tests._infra import locks  # noqa: E402

VERDICTS = ("합격", "복구", "사용자 보고", "미완료")
NOT_RUN = "미실행"
"""Shown by ``run_all`` and ``make_report`` for a missing script or result; ``write_result`` refuses it."""

MAX_CPU_SLOTS = 3
MAX_JSON_BYTES = 1_000_000

_SLOTS_ENV = "OPTRAY_BENCH_SLOTS_HELD"  # tells a child process how many slots its parent holds
_GPU_ENV = "OPTRAY_BENCH_GPU_HELD"  # tells a child process its parent holds gpu.lock

_held = types.SimpleNamespace(slots=False, gpu=0, section=False, perf=False)
_gpu_guard = threading.RLock()


def quick() -> bool:
    """True under ``OPTRAY_BENCH_QUICK=1``: use the smallest useful grids (a smoke test, never a verdict)."""
    return os.environ.get("OPTRAY_BENCH_QUICK") == "1"


def official() -> bool:
    """True under ``OPTRAY_BENCH_OFFICIAL=1``, set only for the lead's drain through ``run_all.py --timed``."""
    return os.environ.get("OPTRAY_BENCH_OFFICIAL") == "1"


def _local_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "optray" / "bench_p0"


def _check_exp(exp: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", exp):
        raise ValueError(f"experiment ID {exp!r} must be a plain name such as E1a or E2.S-T")
    return exp


# ---- JSON data ----------------------------------------------------------------


def _plain(obj: Any, *, strict: bool = False, where: str = "$") -> Any:
    """JSON-ready copy of ``obj``. ``strict`` turns non-finite floats into strings, which JSON can hold."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, float):
        if strict and not math.isfinite(obj):
            return "NaN" if math.isnan(obj) else ("Infinity" if obj > 0 else "-Infinity")
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Mapping):
        out = {}
        for key, value in obj.items():
            name = _plain(key, where=where)
            if not isinstance(name, bool | int | float | str):
                raise TypeError(f"{where}: dictionary key {key!r} is not a string or number")
            out[str(name)] = _plain(value, strict=strict, where=f"{where}.{name}")
        return out
    if isinstance(obj, list | tuple):
        return [_plain(item, strict=strict, where=f"{where}[{i}]") for i, item in enumerate(obj)]
    raise TypeError(f"{where}: {type(obj).__name__} is not JSON data; convert it first")


def param_hash(params: Any) -> str:
    """sha256 of the canonical JSON of ``params``: the same in every process and run."""
    text = json.dumps(_plain(params), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write ``data`` to a temporary file next to ``path``, then ``os.replace`` it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(50):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: a virus scanner or a reader has the target open for a moment
                if attempt == 49:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    data = (json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{path.name} would be {len(data):,} bytes (limit {MAX_JSON_BYTES:,}); use a smaller table")
    return atomic_write_bytes(path, data)


# ---- results ------------------------------------------------------------------

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<=": operator.le,
    "<": operator.lt,
    ">=": operator.ge,
    ">": operator.gt,
    "==": operator.eq,
    "abs<=": lambda value, limit: abs(value) <= limit,
}


@dataclass(frozen=True)
class Criterion:
    """One pass limit: ``value op limit``. ``value`` holds the worst value when cases are aggregated."""

    name: str
    value: Any
    limit: Any
    op: str
    case: str = ""
    unit: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"criterion {self.name!r}: op {self.op!r} is not one of {sorted(_OPS)}")
        for attr in ("value", "limit"):
            scalar = _plain(getattr(self, attr), where=f"criterion {self.name!r} {attr}")
            if not isinstance(scalar, bool | int | float | str):
                raise TypeError(f"criterion {self.name!r}: {attr} must be one number, bool or string, got {scalar!r}")
            object.__setattr__(self, attr, scalar)

    @property
    def passed(self) -> bool:
        numeric = isinstance(self.value, int | float) and isinstance(self.limit, int | float)
        return bool(_OPS[self.op](self.value, self.limit)) if numeric or self.op == "==" else False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "case": self.case,
            "value": self.value,
            "limit": self.limit,
            "op": self.op,
            "unit": self.unit,
            "passed": self.passed,
            "note": self.note,
        }


def results_dir() -> Path:
    """Where results go now: ``RESULTS``, or a folder outside the repo for a quick run."""
    override = os.environ.get("OPTRAY_BENCH_RESULTS_DIR")
    if override:
        return Path(override)
    return _local_dir() / "quick" / REPO.name if quick() else RESULTS


def result_path(exp: str) -> Path:
    return results_dir() / f"{_check_exp(exp)}.json"


def read_result(exp: str) -> dict[str, Any] | None:
    """The parsed result of ``exp``, or ``None`` if there is none."""
    try:
        return json.loads(result_path(exp).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _strings(value: str | Iterable[str], name: str) -> list[str]:
    items = [value] if isinstance(value, str) else list(value)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{name} must hold strings, got {item!r}")
    return items


def _negative_controls(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for item in items:
        missing = {"name", "expected", "observed", "ok"} - set(item)
        if missing:
            raise ValueError(f"negative control {item!r} lacks {sorted(missing)}")
        control = _plain(item, strict=True, where="negative_controls")
        if not isinstance(control["ok"], bool):
            raise TypeError(f"negative control {control['name']!r}: ok must be a bool, got {control['ok']!r}")
        out.append(control)
    return out


def _check_verdict(
    verdict: str,
    criteria: list[Criterion],
    recovery: list[str],
    controls: list[dict[str, Any]],
    checked_range: Any,
) -> None:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict {verdict!r} is not one of {VERDICTS}")
    if verdict not in ("합격", "복구"):
        return
    problems = []
    if not criteria:
        problems.append("no criterion")
    if verdict == "합격" and not all(c.passed for c in criteria):
        problems.append(f"failed criteria {[c.name for c in criteria if not c.passed]}")
    if verdict == "복구" and not recovery:
        problems.append("no recovery action recorded")
    if not controls:
        problems.append("no negative control (preamble rule 5)")
    if not all(c["ok"] for c in controls):
        problems.append(f"failed negative controls {[c['name'] for c in controls if not c['ok']]}")
    if not checked_range:
        problems.append("no checked_range (preamble rule 6)")
    if problems:
        raise ValueError(f"verdict {verdict} needs: {'; '.join(problems)}")


def write_result(
    exp: str,
    verdict: str,
    summary_ko: str,
    criteria: Iterable[Criterion],
    *,
    recovery: str | Iterable[str] = (),
    proposals: Mapping[str, Any] | None = None,
    negative_controls: Iterable[Mapping[str, Any]] = (),
    checked_range: Any = None,
    timing: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    notes_ko: str | Iterable[str] = (),
) -> Path:
    """Validate and write one experiment's result JSON; see the module docstring for what is refused."""
    path = result_path(exp)
    criteria = list(criteria)
    for criterion in criteria:
        if not isinstance(criterion, Criterion):
            raise TypeError(f"criteria must be Criterion objects, got {criterion!r}")
        for attr in ("value", "limit"):
            scalar = getattr(criterion, attr)
            if isinstance(scalar, float) and not math.isfinite(scalar):
                raise ValueError(f"criterion {criterion.name!r} (case {criterion.case!r}): {attr} is {scalar}")
    if not isinstance(summary_ko, str) or not summary_ko.strip() or "\n" in summary_ko:
        raise ValueError(f"summary_ko must be one line, got {summary_ko!r}")
    recovery = _strings(recovery, "recovery")
    controls = _negative_controls(negative_controls)
    checked_range = _plain(checked_range, strict=True, where="checked_range")
    _check_verdict(verdict, criteria, recovery, controls, checked_range)

    proposals = _plain(dict(proposals or {}), where="proposals")
    for key, value in proposals.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"proposal {key!r} is {value}")
    if timing is not None:
        timing = _plain(timing, strict=True, where="timing")
        if "official" not in timing:
            raise ValueError("timing must say whether it is official; use TimedRecord.timing()")
        if timing["official"] and not official():
            raise ValueError("timing claims official without OPTRAY_BENCH_OFFICIAL=1 (only the lead's drain sets it)")
    params = _plain(params, strict=True, where="params")
    notes_ko = _strings(notes_ko, "notes_ko")

    env = env_info()
    if official():
        env["measured_from"] = _measured_from(path)
    env["checkpoints"] = {
        ckpt.path.name: {
            "entries": len(ckpt),
            "hits": ckpt.hits,
            "puts": ckpt.puts,
            "hit_commits": sorted(ckpt.hit_commits),
        }
        for ckpt in _checkpoints.values()
    }
    return _write_json(
        path,
        {
            "exp": exp,
            "verdict": verdict,
            "summary_ko": summary_ko,
            "criteria": [c.to_dict() for c in criteria],
            "recovery": recovery,
            "proposals": proposals,
            "negative_controls": controls,
            "checked_range": checked_range,
            "timing": timing,
            "params": params,
            "notes_ko": notes_ko,
            "env": _plain(env, strict=True, where="env"),
        },
    )


def _measured_from(path: Path) -> dict[str, Any] | None:
    """Where the numbers an official run inherits were measured (plan 416): the result it replaces, or what that one
    inherited. ``env`` itself names only the drain's commit, which never ran those numbers."""
    try:
        previous = json.loads(path.read_text(encoding="utf-8")).get("env") or {}
    except (OSError, ValueError):
        return None
    if previous.get("measured_from"):
        return previous["measured_from"]
    return {key: previous.get(key) for key in ("git_commit", "git_dirty", "official", "time_utc")}


def write_detail(exp: str, detail: Any) -> Path:
    """Write the per-case sidecar ``<exp>.detail.json`` (also under ``MAX_JSON_BYTES``)."""
    return _write_json(results_dir() / f"{_check_exp(exp)}.detail.json", _plain(detail, strict=True, where="detail"))


# ---- environment --------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, encoding="utf-8", errors="replace", timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _git_dirty() -> bool | None:
    """True if anything outside ``results/`` differs from the commit, untracked files included."""
    status = _git("status", "--porcelain", "--", ".", ":(exclude)scripts/bench_p0/results")
    return None if status is None else bool(status)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _optray_file() -> str | None:
    try:
        import optray
    except ImportError:
        return None
    return str(Path(optray.__file__).resolve())


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with contextlib.suppress(OSError), winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
    return platform.processor()


def _power() -> dict[str, Any]:
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    if battery is None:
        return {"source": "AC (no battery)", "battery_percent": None}
    source = {True: "AC", False: "battery"}.get(battery.power_plugged, "unknown")
    return {"source": source, "battery_percent": battery.percent}


def _cpu_snapshot(exclude: set[int]) -> tuple[dict[int, tuple[str, float, float]], int]:
    """{pid: (name, read time, CPU seconds)} of the other processes, and how many could not be read."""
    snapshot, denied = {}, 0
    for proc in psutil.process_iter():
        if proc.pid == 0 or proc.pid in exclude:  # pid 0 is the System Idle Process: its CPU time is idle time
            continue
        try:
            times = proc.cpu_times()
            snapshot[proc.pid] = (proc.name(), time.perf_counter(), times.user + times.system)
        except psutil.Error:
            denied += 1
    return snapshot, denied


def _run_pids() -> set[int]:
    me = psutil.Process()
    pids = {me.pid}
    with contextlib.suppress(psutil.Error):
        pids.update(child.pid for child in me.children(recursive=True))
    return pids


def other_cpu(window_s: float = 0.5, top: int = 5) -> dict[str, Any]:
    """CPU use of the processes outside this run (this process and its descendants), in % of the whole machine."""
    exclude = _run_pids()
    before, _ = _cpu_snapshot(exclude)
    time.sleep(window_s)
    exclude |= _run_pids()
    after, denied = _cpu_snapshot(exclude)
    n_cpu = psutil.cpu_count() or 1
    rows = []
    for pid, (name, t1, cpu1) in after.items():
        if pid in before:
            _, t0, cpu0 = before[pid]
            if t1 > t0 and cpu1 >= cpu0:  # a reused pid can go backwards
                rows.append({"pid": pid, "name": name, "pct": (cpu1 - cpu0) / (t1 - t0) / n_cpu * 100.0})
    rows.sort(key=lambda row: row["pct"], reverse=True)
    return {
        "others_pct": sum(row["pct"] for row in rows),
        "window_s": window_s,
        "n_processes": len(rows),
        "n_denied": denied,
        "top": rows[:top],
    }


def env_info() -> dict[str, Any]:
    """Where and on what a result was measured; ``write_result`` adds it to every result."""
    memory = psutil.virtual_memory()
    optray_file = _optray_file()
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git_dirty(),
        "python": platform.python_version(),
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "pygfx": _package_version("pygfx"),
        "wgpu": _package_version("wgpu"),
        "rendercanvas": _package_version("rendercanvas"),
        "cadquery_ocp": _package_version("cadquery-ocp"),
        "optray_file": optray_file,
        "optray_in_repo": optray_file is not None and Path(optray_file).is_relative_to(REPO / "src"),
        "cpu": _cpu_name(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": memory.total / 2**30,
        "ram_available_gb": memory.available / 2**30,
        "power": _power(),
        "cpu_other": other_cpu(),
        "quick": quick(),
        "official": official(),
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# ---- CPU and GPU sharing ------------------------------------------------------

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_execution_state(flags: int) -> int | None:
    """``SetThreadExecutionState``: returns the previous state (0 if the call failed), ``None`` off Windows."""
    if sys.platform != "win32":
        return None
    function = ctypes.WinDLL("kernel32").SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    return function(flags)


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Stop idle sleep for the block (Windows; nothing elsewhere). Changes no power setting."""
    previous = _set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        if previous:
            _set_execution_state(previous)


@contextlib.contextmanager
def _exported(name: str, value: str) -> Iterator[None]:
    """``os.environ[name] = value`` for the block, so a child process knows what this process holds."""
    before = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before


@functools.lru_cache(maxsize=1)
def _openblas() -> tuple[tuple[Callable[[], int], Callable[[int], None]], ...]:
    """(get, set) of the thread count of numpy's and scipy's bundled OpenBLAS (threadpoolctl is not a dependency)."""
    found = []
    for package in ("numpy", "scipy"):
        folder = Path(importlib.import_module(package).__file__).parent.parent / f"{package}.libs"
        for path in sorted(folder.glob("*openblas*")):
            lib = ctypes.CDLL(str(path))
            for suffix in ("64_", ""):
                getter = getattr(lib, f"scipy_openblas_get_num_threads{suffix}", None)
                if getter is not None:
                    found.append((getter, getattr(lib, f"scipy_openblas_set_num_threads{suffix}")))
                    break
    return tuple(found)


@contextlib.contextmanager
def _thread_limits(n: int) -> Iterator[None]:
    import scipy.fft

    from optray.wave.fft import fft_threads_scope

    pools = _openblas()
    before = [get() for get, _ in pools]
    for _, set_threads in pools:
        set_threads(n)
    try:
        with scipy.fft.set_workers(n), fft_threads_scope(n):
            yield
    finally:
        for (_, set_threads), count in zip(pools, before, strict=True):
            set_threads(count)


def _inherited_slots() -> int:
    """Slots already held for this process: by ``cpu_slots`` in a parent script, or by the pytest session."""
    held = os.environ.get(_SLOTS_ENV)
    if held:
        return int(held)
    return 1 if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("PYTEST_XDIST_WORKER") else 0


def _gpu_held() -> bool:
    """This process, or the parent that started it, holds ``gpu.lock``."""
    return bool(_held.gpu or os.environ.get(_GPU_ENV))


@contextlib.contextmanager
def cpu_slots(n: int) -> Iterator[list[int]]:
    """Hold ``n`` pytest slots and limit threads to ``n``; yields the slot indices (see the module docstring)."""
    if not 1 <= n <= MAX_CPU_SLOTS:
        raise ValueError(f"cpu_slots takes n in 1..{MAX_CPU_SLOTS} (preamble rule 8), got {n}")
    if _gpu_held() and not (_held.perf or _inherited_slots()):  # with slots already held no wait follows
        raise RuntimeError("cpu_slots inside gpu_exclusive: nest as timed_section > cpu_slots > gpu_exclusive")
    if _held.slots:
        raise RuntimeError("cpu_slots inside cpu_slots: it would wait for slots this process holds")
    _held.slots = True
    try:
        if _held.perf:  # an official section owns every slot and times the job's real thread budget
            yield []
            return
        inherited = _inherited_slots()
        with keep_awake():
            if inherited:
                with _thread_limits(min(n, inherited)):
                    yield []
            else:
                locks.wait_while_perf_pending()
                with locks.acquire_slots(n) as slots, _exported(_SLOTS_ENV, str(n)), _thread_limits(n):
                    yield slots
    finally:
        _held.slots = False


@contextlib.contextmanager
def gpu_exclusive() -> Iterator[None]:
    """Hold ``gpu.lock`` for the block; re-entrant. All GPU use goes inside it."""
    with _gpu_guard, keep_awake():
        if _gpu_held():
            lock = contextlib.nullcontext()
            exported = contextlib.nullcontext()
        else:
            # Only with no slot held: a waiting perf runner needs our slots, so waiting for its flag would deadlock.
            if not (_held.perf or _held.slots or _inherited_slots()):
                locks.wait_while_perf_pending()
            lock = locks.gpu_lock()
            exported = _exported(_GPU_ENV, "1")
        with lock, exported:
            _held.gpu += 1
            try:
                yield
            finally:
                _held.gpu -= 1


# ---- timing -------------------------------------------------------------------


@dataclass
class TimedRecord:
    """Hygiene record of one ``timed_section``: which locks it held and how quiet the machine was."""

    official: bool
    gpu: bool
    power: dict[str, Any]
    lock_wait_s: float = 0.0
    cpu_other_before: dict[str, Any] | None = None
    cpu_other_after: dict[str, Any] | None = None
    samples_ms: list[float] = field(default_factory=list)

    @contextlib.contextmanager
    def sample(self) -> Iterator[None]:
        """Time one cold sample: the FFT-layer caches are emptied before the clock starts."""
        fft = sys.modules.get("optray.wave.fft")
        if fft is not None:  # not imported: nothing is cached yet
            fft.clear_caches()
        start = time.perf_counter()
        yield
        self.samples_ms.append((time.perf_counter() - start) * 1e3)

    def timing(self, samples_ms: Iterable[float] | None = None, **extra: Any) -> dict[str, Any]:
        """The ``timing`` value for ``write_result``; call it after the ``with`` block."""
        samples = [float(s) for s in (self.samples_ms if samples_ms is None else samples_ms)]
        array = np.asarray(samples, dtype=float)
        return {
            "official": self.official,
            "samples_ms": samples,
            "p95_ms": float(np.percentile(array, 95)) if samples else None,
            "max_ms": float(array.max()) if samples else None,
            "median_ms": float(np.median(array)) if samples else None,
            "gpu": self.gpu,
            "power": self.power,
            "lock_wait_s": self.lock_wait_s,
            "cpu_other_before": self.cpu_other_before,
            "cpu_other_after": self.cpu_other_after,
            **extra,
        }


@contextlib.contextmanager
def timed_section(gpu: bool = False) -> Iterator[TimedRecord]:
    """A timing section: exclusive under ``OPTRAY_BENCH_OFFICIAL=1``, lock-free otherwise (see the module docstring)."""
    for name, active in (("timed_section", _held.section), ("cpu_slots", _held.slots), ("gpu_exclusive", _gpu_held())):
        if active:
            raise RuntimeError(f"timed_section inside {name}: nest as timed_section > cpu_slots > gpu_exclusive")
    record = TimedRecord(official=official(), gpu=gpu, power=_power())
    _held.section = True
    try:
        if not record.official:
            with keep_awake():
                yield record
            return
        if _inherited_slots():
            raise RuntimeError("official timing under pytest or a parent's cpu_slots would wait for held slots")
        start = time.monotonic()
        with keep_awake(), locks.acquire_perf_exclusive(), _exported(_SLOTS_ENV, str(locks.N_SLOTS)):
            _held.perf = True
            try:
                with gpu_exclusive() if gpu else contextlib.nullcontext():
                    record.lock_wait_s = time.monotonic() - start
                    record.cpu_other_before = other_cpu()
                    yield record
                    record.cpu_other_after = other_cpu()
            finally:
                _held.perf = False
    finally:
        _held.section = False


# ---- checkpoints --------------------------------------------------------------


class Checkpoint:
    """Append-only JSONL store of finished cases, safe across restarts (see the module docstring)."""

    def __init__(self, exp: str, path: Path) -> None:
        self.exp = exp
        self.path = path
        self.hits = 0
        self.puts = 0
        self.hit_commits: set[str] = set()
        self.bad_lines = 0
        self._lock = threading.Lock()
        self._commit = _git("rev-parse", "HEAD")
        self._entries: dict[str, dict[str, Any]] = {}
        self._cut_tail = False
        self._load()

    def _load(self) -> None:
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return
        self._cut_tail = bool(data) and not data.endswith(b"\n")
        for line in data.split(b"\n"):
            if not line.strip():
                continue
            try:
                entry = json.loads(line.decode("utf-8"))
                self._entries[entry["key"]] = {"value": entry["value"], "commit": entry.get("commit")}
            except (ValueError, KeyError, TypeError, AttributeError):  # a crash cut this line short: it runs again
                self.bad_lines += 1

    def __contains__(self, params: Any) -> bool:
        return param_hash(params) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, params: Any, default: Any = None) -> Any:
        entry = self._entries.get(param_hash(params))
        if entry is None:
            return default
        self.hits += 1
        self.hit_commits.add(str(entry.get("commit")))
        return entry["value"]

    def put(self, params: Any, value: Any) -> Any:
        key = param_hash(params)
        entry = {
            "key": key,
            "params": _plain(params),
            "value": _plain(value, where="checkpoint value"),
            "commit": self._commit,
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        line = json.dumps(entry, ensure_ascii=False)
        stored = json.loads(line)  # exactly what a restart would read back
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "ab") as fh:
                fh.write((("\n" if self._cut_tail else "") + line + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            self._cut_tail = False
            self._entries[key] = {"value": stored["value"], "commit": stored["commit"]}
            self.puts += 1
        return stored["value"]

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
        self._entries.clear()
        self._cut_tail = False


_checkpoints: dict[Path, Checkpoint] = {}


def checkpoint(exp: str) -> Checkpoint:
    """The process's ``Checkpoint`` of ``exp`` in this worktree and run mode (real, quick, official)."""
    override = os.environ.get("OPTRAY_BENCH_CKPT_DIR")
    folder = Path(override) if override else _local_dir() / "ckpt" / REPO.name
    mode = (".quick" if quick() else "") + (".official" if official() else "")
    path = folder / f"{_check_exp(exp)}{mode}.jsonl"
    if path not in _checkpoints:
        _checkpoints[path] = Checkpoint(exp, path)
    return _checkpoints[path]


# ---- lens files ---------------------------------------------------------------


def zmx_path(name: str) -> Path:
    """``tests/data/zmx/<name>`` by exact file name in any letter case; looks in that one folder only."""
    if Path(name).name != name:
        raise ValueError(f"zmx_path takes a bare file name, got {name!r}")
    with os.scandir(ZMX_DIR) as entries:
        names = [entry.name for entry in entries if entry.is_file()]
    if name in names:
        return ZMX_DIR / name
    matches = [n for n in names if n.casefold() == name.casefold()]
    if len(matches) != 1:
        raise FileNotFoundError(f"{name!r} is not a file name in {ZMX_DIR} (matches: {matches})")
    return ZMX_DIR / matches[0]
