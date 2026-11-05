"""Tests of scripts/bench_p0/{common,run_all,make_report,conftest}.py (lane sheet row p0-harness).

Run: ``uv run pytest scripts/bench_p0/tests/test_common.py -n 1``. Locks, results and checkpoints live in ``tmp_path``.
The fake experiments are written into ``tmp_path`` too, so these tests never start a real one, also after other lanes
merge theirs. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import common
import make_report
import numpy as np
import psutil
import pytest
import run_all
import scipy.fft

from optray.wave import fft as optray_fft
from tests._infra import locks

BENCH_P0 = common.BENCH_P0
REAL_INHERITED_SLOTS = common._inherited_slots
REAL_OTHER_CPU = common.other_cpu
FAST_CPU = {"others_pct": 1.5, "window_s": 0.0, "n_processes": 0, "n_denied": 0, "top": []}
IMPORT_COMMON = f"import sys\nsys.path.insert(0, {str(BENCH_P0)!r})\nimport common\n"
NC = {"name": "심은 결함", "expected": "검출", "observed": "검출", "ok": True}
GOOD = {"negative_controls": [NC], "checked_range": {"w_mm": [1, 2]}}
PASSING = common.Criterion("위치", 1e-10, 1e-9, "<=", unit="mm")
FAILING = common.Criterion("위치", 1e-8, 1e-9, "<=", unit="mm")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Private locks, results and checkpoints; lock-taking paths run for real instead of seeing the pytest session."""
    monkeypatch.setenv("OPTRAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "30")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path / "ckpt"))
    for name in ("OPTRAY_BENCH_QUICK", "OPTRAY_BENCH_OFFICIAL", common._SLOTS_ENV, common._GPU_ENV):
        monkeypatch.setenv(name, "0")  # so that teardown also undoes what run_all.main sets in os.environ
        monkeypatch.delenv(name)
    monkeypatch.setattr(common, "_inherited_slots", lambda: 0)
    monkeypatch.setattr(common, "other_cpu", lambda *args, **kwargs: dict(FAST_CPU))
    monkeypatch.setattr(common, "_checkpoints", {})


def child_env(*drop: str, **extra: str) -> dict[str, str]:
    """The environment of a process outside this pytest session."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_") and k not in drop}
    return {**env, "PYTHONIOENCODING": "utf-8", **extra}


def run_py(body: str, *drop: str, cwd: Path | None = None, **extra: str) -> subprocess.CompletedProcess:
    code = IMPORT_COMMON + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=common.REPO if cwd is None else cwd,
        env=child_env(*drop, **extra),
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )


class Holder:
    """A process outside this pytest session that holds something until told to stop."""

    def __init__(self, body: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", IMPORT_COMMON + textwrap.dedent(body)],
            cwd=common.REPO,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
        )
        assert self.proc.stdout.readline().strip() == "held", "holder failed to start"

    def __enter__(self) -> Holder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()
        self.proc.wait(timeout=30)


def taken(lock: locks.FileLock) -> bool:
    """Whether someone holds ``lock``: this process too, since Windows locks are per handle."""
    if lock.try_acquire():
        lock.release()
        return False
    return True


def slots_taken() -> list[int]:
    return [i for i in range(locks.N_SLOTS) if taken(locks.slot_lock(i))]


def execution_state() -> int:
    """This thread's ``SetThreadExecutionState`` flags, read without changing them."""
    function = ctypes.WinDLL("kernel32").SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    state = function(common.ES_CONTINUOUS)
    function(state)
    return state


def blas_threads() -> list[int]:
    return [get() for get, _ in common._openblas()]


def leave_pytest(monkeypatch) -> None:
    """Make child processes of this test look like plain script runs."""
    for name in [k for k in os.environ if k.startswith("PYTEST_")]:
        monkeypatch.delenv(name)


# ---- import paths ---------------------------------------------------------------


def test_a_script_gets_the_repo_packages_and_proto(tmp_path):
    done = run_py(
        """
        import proto
        import tests
        import tests.data
        from tests._infra import locks
        print(tests.__file__, locks.__file__, proto.__file__, list(tests.data.__path__)[0], sep="\\n")
        print(sys.path[0], sys.path[1], sep="\\n")
        """,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    lines = [Path(line) for line in done.stdout.splitlines()]
    assert lines[0] == common.REPO / "tests" / "__init__.py"
    assert lines[1] == common.REPO / "tests" / "_infra" / "locks.py"
    assert lines[2] == BENCH_P0 / "proto" / "__init__.py"
    assert lines[3] == common.REPO / "tests" / "data"
    assert lines[4:6] == [common.REPO, BENCH_P0]


def test_real_script_start_finds_everything(tmp_path):
    done = subprocess.run(
        [sys.executable, str(BENCH_P0 / "make_report.py")],
        cwd=tmp_path,
        env=child_env(),
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "results" / "report_tables.md").is_file()


def test_constants_point_into_the_repo():
    assert (common.REPO / "pyproject.toml").is_file()
    assert common.RESULTS == common.REPO / "scripts" / "bench_p0" / "results"
    assert (common.RESULTS / ".gitkeep").is_file()


def test_tests_folder_stays_out_of_the_package_namespace():
    """With an __init__.py its modules would be tests.*, which clashes with the repo's tests package."""
    assert not (BENCH_P0 / "tests" / "__init__.py").exists()


# ---- conftest -------------------------------------------------------------------


def _plugins_of(path: Path) -> list[str]:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "pytest_plugins":
            return ast.literal_eval(node.value)
    raise AssertionError(f"no pytest_plugins in {path}")


def test_conftest_has_the_plugins_of_the_main_conftest():
    assert _plugins_of(BENCH_P0 / "conftest.py") == _plugins_of(common.REPO / "tests" / "conftest.py")


def probe_slots_held_by_this_session(monkeypatch):
    """Collected only by the child pytest below (``python_functions=probe_*``): writes how many slots are taken."""
    monkeypatch.setenv("OPTRAY_LOCK_DIR", os.environ["OPTRAY_BENCH_PROBE_LOCKS"])
    Path(os.environ["OPTRAY_BENCH_PROBE_OUT"]).write_text(str(len(slots_taken())), encoding="utf-8")


def _child_pytest(tmp_path, *args: str, **env: str) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "held.txt"
    session_locks = str(tmp_path / "session_locks")
    command = [sys.executable, "-m", "pytest", str(Path(__file__).relative_to(common.REPO))]
    command += ["-o", "python_functions=probe_*", "-p", "no:cacheprovider", "-q", *args]
    done = subprocess.run(
        command,
        cwd=common.REPO,
        env=child_env(
            OPTRAY_LOCK_DIR=session_locks,
            OPTRAY_BENCH_PROBE_LOCKS=session_locks,
            OPTRAY_BENCH_PROBE_OUT=str(out),
            **env,
        ),
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )
    return done, out


def test_pytest_n1_in_this_folder_really_holds_one_slot(tmp_path):
    done, out = _child_pytest(tmp_path, "-n", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert out.read_text(encoding="utf-8") == "1"


def test_slot_probe_can_tell_no_slot_held(tmp_path):
    """Negative control of the test above: the plugin's opt-out leaves every slot free."""
    done, out = _child_pytest(tmp_path, "-n", "1", OPTRAY_NO_SLOTS="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert out.read_text(encoding="utf-8") == "0"


def test_worktree_guard_is_active_in_this_folder(tmp_path):
    done, _ = _child_pytest(tmp_path, OPTRAY_WORKTREE=str(tmp_path))
    assert done.returncode == 3, done.stdout + done.stderr
    assert "worktree_guard" in done.stdout + done.stderr


# ---- Criterion ------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, limit, op, passed",
    [
        (1.0, 1.0, "<=", True),
        (1.0001, 1.0, "<=", False),
        (0.5, 1.0, "<", True),
        (1.0, 1.0, "<", False),
        (1.0, 1.0, ">=", True),
        (0.5, 1.0, ">=", False),
        (2.0, 1.0, ">", True),
        (1.0, 1.0, ">", False),
        (3, 3, "==", True),
        (3, 4, "==", False),
        (True, True, "==", True),
        (False, True, "==", False),
        (-0.4, 0.5, "abs<=", True),
        (-0.6, 0.5, "abs<=", False),
        ("검증", "검증", "==", True),
        ("미검증", "검증", "==", False),
        ("측정 불가", 1e-9, "<=", False),
        (1e-10, "한도", "<=", False),
        (np.float64(0.5), np.float32(1.0), "<=", True),
        (np.int64(2), 1, ">", True),
        (np.bool_(True), True, "==", True),
        (math.nan, 1.0, "<=", False),
        (math.nan, 1.0, ">=", False),
        (math.nan, 1.0, "abs<=", False),
        (math.nan, math.nan, "==", False),
    ],
)
def test_criterion_passed(value, limit, op, passed):
    result = common.Criterion("c", value, limit, op).passed
    assert result is passed


def test_criterion_converts_numpy_and_refuses_what_is_not_one_scalar():
    criterion = common.Criterion("c", np.float64(0.5), np.int64(1), "<=", case="경우", unit="mm", note="비고")
    assert type(criterion.value) is float and type(criterion.limit) is int
    assert criterion.to_dict() == {
        "name": "c",
        "case": "경우",
        "value": 0.5,
        "limit": 1,
        "op": "<=",
        "unit": "mm",
        "passed": True,
        "note": "비고",
    }
    with pytest.raises(ValueError, match="op"):
        common.Criterion("c", 1.0, 1.0, "<<")
    with pytest.raises(TypeError, match="one number"):
        common.Criterion("c", np.array([1.0, 2.0]), 1.0, "<=")
    with pytest.raises(TypeError, match="one number"):
        common.Criterion("c", None, 1.0, "<=")
    with pytest.raises(TypeError):
        common.Criterion("c", 1 + 2j, 1.0, "<=")


# ---- write_result ---------------------------------------------------------------


def test_write_result_writes_the_documented_format(tmp_path):
    path = common.write_result(
        "E1x",
        "합격",
        "위치 오차가 한도 안이다",
        [PASSING],
        proposals={"ac25.max_pos_mm": np.float64(2e-9)},
        timing={"official": False, "samples_ms": [1.0]},
        params={"grid": np.arange(3), "path": Path("a/b"), "nan": math.nan, "n": np.int32(4), "t": (1, 2)},
        notes_ko=["메모"],
        **GOOD,
    )
    assert path == tmp_path / "results" / "E1x.json"
    assert path == common.result_path("E1x")
    raw = path.read_bytes()
    assert "위치 오차가 한도 안이다".encode() in raw  # ensure_ascii=False, UTF-8
    data = json.loads(raw)
    assert list(data) == [
        "exp",
        "verdict",
        "summary_ko",
        "criteria",
        "recovery",
        "proposals",
        "negative_controls",
        "checked_range",
        "timing",
        "params",
        "notes_ko",
        "env",
    ]
    assert data == common.read_result("E1x")
    assert data["exp"] == "E1x" and data["verdict"] == "합격"
    assert data["criteria"] == [PASSING.to_dict()] and data["criteria"][0]["passed"] is True
    assert data["proposals"] == {"ac25.max_pos_mm": 2e-9}
    assert data["negative_controls"] == [NC]
    assert data["params"] == {"grid": [0, 1, 2], "path": "a/b", "nan": "NaN", "n": 4, "t": [1, 2]}
    assert data["notes_ko"] == ["메모"] and data["recovery"] == []
    assert data["env"]["python"]
    assert list((tmp_path / "results").iterdir()) == [path]  # no temporary file left


def test_write_result_is_strict_json_even_with_infinities_in_params():
    path = common.write_result("E1x", "미완료", "요약", [], params={"a": math.inf, "b": -math.inf})
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    assert data["params"] == {"a": "Infinity", "b": "-Infinity"}


@pytest.mark.parametrize("verdict", common.VERDICTS)
def test_every_verdict_word_can_be_written(verdict):
    path = common.write_result("E1x", verdict, "요약", [PASSING], recovery=["조치"], **GOOD)
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == verdict


@pytest.mark.parametrize("verdict", ["합격!", "pass", "미실행", "", "사용자보고"])
def test_any_other_verdict_word_is_refused(verdict):
    with pytest.raises(ValueError, match="verdict"):
        common.write_result("E1x", verdict, "요약", [PASSING], **GOOD)
    assert not common.result_path("E1x").exists()


@pytest.mark.parametrize(
    "criterion",
    [
        common.Criterion("c", math.nan, 1.0, "<="),
        common.Criterion("c", np.float64("nan"), 1.0, "<="),
        common.Criterion("c", math.inf, 1.0, ">="),
        common.Criterion("c", 1.0, math.inf, "<="),
        common.Criterion("c", 1.0, math.nan, "<="),
    ],
)
@pytest.mark.parametrize("verdict", ["합격", "미완료", "사용자 보고"])
def test_nan_or_infinity_in_a_criterion_is_refused(criterion, verdict):
    with pytest.raises(ValueError, match="criterion"):
        common.write_result("E1x", verdict, "요약", [criterion], **GOOD)
    assert not common.result_path("E1x").exists()


@pytest.mark.parametrize(
    "verdict, criteria, kwargs, message",
    [
        ("합격", [], GOOD, "no criterion"),
        ("합격", [FAILING], GOOD, "failed criteria"),
        ("합격", [PASSING], {"checked_range": "x"}, "no negative control"),
        ("합격", [PASSING], {"checked_range": "x", "negative_controls": [{**NC, "ok": False}]}, "failed negative"),
        ("합격", [PASSING], {"negative_controls": [NC]}, "no checked_range"),
        ("복구", [PASSING], GOOD, "no recovery"),
        ("복구", [], {**GOOD, "recovery": ["조치"]}, "no criterion"),
        ("복구", [PASSING], {"checked_range": "x", "recovery": ["조치"]}, "no negative control"),
        ("복구", [PASSING], {"negative_controls": [NC], "recovery": ["조치"]}, "no checked_range"),
    ],
)
def test_a_pass_verdict_needs_its_evidence(verdict, criteria, kwargs, message):
    with pytest.raises(ValueError, match=message):
        common.write_result("E1x", verdict, "요약", criteria, **kwargs)


def test_recovery_verdict_allows_the_plan_limit_to_fail():
    """E6-style: the plan limit fails and the recovery limit passes."""
    criteria = [FAILING, common.Criterion("위치 복구 한도", 1e-8, 1e-6, "<=", unit="mm")]
    common.write_result("E6", "복구", "복구 한도 안", criteria, recovery=["상한 = 측정 × 2"], **GOOD)


@pytest.mark.parametrize("verdict", ["사용자 보고", "미완료"])
def test_an_open_verdict_can_record_a_failure_without_evidence(verdict):
    common.write_result("E1x", verdict, "요약", [FAILING])


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"negative_controls": [{"name": "x"}], "checked_range": "x"}, ValueError),
        ({"negative_controls": [{**NC, "ok": "yes"}], "checked_range": "x"}, TypeError),
        ({"negative_controls": [NC], "checked_range": {1, 2}}, TypeError),
        ({"notes_ko": [1], **GOOD}, TypeError),
        ({"recovery": [None], **GOOD}, TypeError),
        ({"params": {"a": 1 + 2j}, **GOOD}, TypeError),
        ({"params": {"a": {1, 2}}, **GOOD}, TypeError),
        ({"params": {"a": object()}, **GOOD}, TypeError),
        ({"proposals": {"ac25.x": math.nan}, **GOOD}, ValueError),
        ({"timing": {"samples_ms": [1.0]}, **GOOD}, ValueError),
        ({"timing": {"official": True}, **GOOD}, ValueError),
    ],
)
def test_malformed_arguments_are_refused(kwargs, error):
    with pytest.raises(error):
        common.write_result("E1x", "합격", "요약", [PASSING], **kwargs)
    assert not common.result_path("E1x").exists()


@pytest.mark.parametrize("summary", ["", "  ", "두 줄\n요약"])
def test_summary_must_be_one_line(summary):
    with pytest.raises(ValueError, match="one line"):
        common.write_result("E1x", "합격", summary, [PASSING], **GOOD)


def test_criteria_must_be_criterion_objects():
    with pytest.raises(TypeError, match="Criterion"):
        common.write_result("E1x", "미완료", "요약", [PASSING.to_dict()])


@pytest.mark.parametrize("exp", ["", "../E1a", "E1/a", "E1\\a", ".hidden", "E1 a"])
def test_experiment_id_must_be_a_plain_name(exp):
    with pytest.raises(ValueError, match="experiment ID"):
        common.write_result(exp, "미완료", "요약", [])


@pytest.mark.parametrize("exp", ["E1a", "E2.S-T", "E2.S-L-B", "E2x.S-EV"])
def test_registry_style_ids_are_plain_names(exp, tmp_path):
    assert common.write_result(exp, "미완료", "요약", []) == tmp_path / "results" / f"{exp}.json"


def test_a_string_is_taken_as_one_recovery_entry_or_note():
    path = common.write_result("E1x", "복구", "요약", [PASSING], recovery="조치", notes_ko="메모", **GOOD)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["recovery"] == ["조치"] and data["notes_ko"] == ["메모"]


def test_oversized_result_is_refused_and_the_old_one_survives():
    common.write_result("E1x", "미완료", "이전 결과", [])
    with pytest.raises(ValueError, match="bytes"):
        common.write_result("E1x", "미완료", "새 결과", [], params={"cases": list(range(400_000))})
    assert common.read_result("E1x")["summary_ko"] == "이전 결과"


def test_a_crash_while_replacing_keeps_the_old_file_and_no_temporary(monkeypatch, tmp_path):
    common.write_result("E1x", "미완료", "이전 결과", [])

    def crash(src, dst):
        raise OSError("disk gone")

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", crash)
        with pytest.raises(OSError, match="disk gone"):
            common.write_result("E1x", "미완료", "새 결과", [])
    assert common.read_result("E1x")["summary_ko"] == "이전 결과"
    assert [p.name for p in (tmp_path / "results").iterdir()] == ["E1x.json"]


def test_replace_retries_while_windows_has_the_target_open(monkeypatch, tmp_path):
    real_replace = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError("in use")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    assert common.atomic_write_bytes(tmp_path / "x.txt", b"ok").read_bytes() == b"ok"
    assert len(calls) == 3


def test_write_detail_writes_the_sidecar():
    path = common.write_detail("E1x", {"cases": [{"v": np.float64(1.5), "bad": math.nan}]})
    assert path.name == "E1x.detail.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"cases": [{"v": 1.5, "bad": "NaN"}]}


def test_read_result_is_none_without_a_result():
    assert common.read_result("E1x") is None


# ---- quick runs -----------------------------------------------------------------


def test_quick_results_go_outside_the_repo_and_cannot_overwrite_a_real_one(monkeypatch, tmp_path):
    monkeypatch.delenv("OPTRAY_BENCH_RESULTS_DIR")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert common.results_dir() == common.RESULTS  # the real place without quick
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    path = common.write_result("E1x", "미완료", "요약", [])
    assert path == tmp_path / "local" / "optray" / "bench_p0" / "quick" / common.REPO.name / "E1x.json"
    assert not path.is_relative_to(common.REPO)
    assert json.loads(path.read_text(encoding="utf-8"))["env"]["quick"] is True
    assert not (common.RESULTS / "E1x.json").exists()


@pytest.mark.parametrize(
    "value, expected", [(None, False), ("1", True), ("0", False), ("", False), ("true", False), ("2", False)]
)
def test_flags_are_on_only_for_exactly_1(monkeypatch, value, expected):
    for name, function in (("OPTRAY_BENCH_QUICK", common.quick), ("OPTRAY_BENCH_OFFICIAL", common.official)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
        assert function() is expected


# ---- env_info -------------------------------------------------------------------


def test_env_info_records_what_the_sheet_lists():
    env = common.env_info()
    assert env["python"] == sys.version.split()[0]
    assert env["numpy"] == np.__version__
    assert env["scipy"] == scipy.__version__
    for name in ("pygfx", "wgpu", "rendercanvas", "cadquery_ocp"):
        assert env[name], name
    assert env["cadquery_ocp"] == importlib.metadata.version("cadquery-ocp")
    assert len(env["git_commit"]) == 40 and isinstance(env["git_dirty"], bool)
    assert Path(env["optray_file"]) == common.REPO / "src" / "optray" / "__init__.py"
    assert env["optray_in_repo"] is True
    assert env["cpu"] and env["cpu_logical"] >= 1 and env["cpu_physical"] >= 1
    assert env["ram_total_gb"] > 1 and 0 < env["ram_available_gb"] <= env["ram_total_gb"]
    assert env["power"]["source"] in ("AC", "AC (no battery)", "battery", "unknown")
    assert env["cpu_other"] == FAST_CPU
    assert env["quick"] is False and env["official"] is False
    json.dumps(env, allow_nan=False)


def test_env_info_reports_an_optray_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "_optray_file", lambda: str(tmp_path / "other" / "optray" / "__init__.py"))
    assert common.env_info()["optray_in_repo"] is False


def test_power_reads_the_battery_state(monkeypatch):
    class Battery:
        percent = 42

        def __init__(self, plugged):
            self.power_plugged = plugged

    for plugged, source in ((True, "AC"), (False, "battery"), (None, "unknown")):
        monkeypatch.setattr(common.psutil, "sensors_battery", lambda plugged=plugged: Battery(plugged))
        assert common._power() == {"source": source, "battery_percent": 42}
    monkeypatch.setattr(common.psutil, "sensors_battery", lambda: None)
    assert common._power()["source"] == "AC (no battery)"


def test_common_and_env_info_pull_in_no_heavy_package():
    done = run_py(
        """
        common.env_info()
        print(sorted({"OCP", "pygfx", "wgpu", "rendercanvas", "PySide6", "pyqtgraph", "pylinalg"} & set(sys.modules)))
        """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def _git_in(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True
    )


def test_dirty_flag_sees_every_change_except_results(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "bench_p0" / "results").mkdir(parents=True)
    (repo / "tracked.py").write_text("a = 1\n", encoding="utf-8")
    _git_in(repo, "init", "-q")
    _git_in(repo, "add", "tracked.py")
    _git_in(repo, "commit", "-q", "-m", "first")
    monkeypatch.setattr(common, "REPO", repo)
    assert common._git_dirty() is False
    assert len(common._git("rev-parse", "HEAD")) == 40

    (repo / "scripts" / "bench_p0" / "results" / "E1x.json").write_text("{}", encoding="utf-8")
    assert common._git_dirty() is False  # a run's own output

    (repo / "new_experiment.py").write_text("b = 1\n", encoding="utf-8")
    assert common._git_dirty() is True  # untracked script: the number would not come from a commit
    (repo / "new_experiment.py").unlink()
    assert common._git_dirty() is False

    (repo / "tracked.py").write_text("a = 2\n", encoding="utf-8")
    assert common._git_dirty() is True


def test_git_failure_is_recorded_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)  # not a repository
    assert common._git("rev-parse", "HEAD") is None
    assert common._git_dirty() is None


def test_other_cpu_counts_processes_outside_the_run_only():
    # In a venv sys.executable is a launcher and the interpreter doing the work is its child, so ask for the pid.
    busy = subprocess.Popen(
        [sys.executable, "-c", "import os\nprint(os.getpid(), flush=True)\nwhile True:\n    pass\n"],
        env=child_env(),
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    busy_pid = int(busy.stdout.readline())
    try:
        seen_from_outside = run_py(
            """
            import json
            print(json.dumps(common.other_cpu(window_s=1.0, top=100000)))
            """
        )
        assert seen_from_outside.returncode == 0, seen_from_outside.stderr
        outside = json.loads(seen_from_outside.stdout)
        inside = REAL_OTHER_CPU(window_s=0.2, top=100000)
    finally:
        with contextlib.suppress(psutil.Error):
            psutil.Process(busy_pid).kill()
        busy.kill()
        busy.wait(timeout=30)
    outside_rows = {row["pid"]: row for row in outside["top"]}
    assert outside_rows[busy_pid]["pct"] > 0  # planted load that this run did not start
    assert outside["others_pct"] >= outside_rows[busy_pid]["pct"]
    inside_pids = {row["pid"] for row in inside["top"]}
    assert busy_pid not in inside_pids  # the same process as a descendant of this run
    assert os.getpid() not in inside_pids
    assert inside["n_processes"] > 1


def test_other_cpu_never_counts_the_idle_process():
    """pid 0 on Windows is the System Idle Process: counted, it would read as a fully busy machine."""
    result = REAL_OTHER_CPU(window_s=0.1, top=100000)
    assert all(row["pid"] != 0 and row["name"] != "System Idle Process" for row in result["top"])
    assert result["n_processes"] == len(result["top"])
    assert REAL_OTHER_CPU(window_s=0.1, top=2)["top"][2:] == []


# ---- keep_awake -----------------------------------------------------------------


def test_keep_awake_sets_and_restores_the_thread_state():
    before = execution_state()
    assert not before & common.ES_SYSTEM_REQUIRED  # the planted difference below would otherwise prove nothing
    with common.keep_awake():
        assert execution_state() == common.ES_CONTINUOUS | common.ES_SYSTEM_REQUIRED
        with common.keep_awake():
            assert execution_state() == common.ES_CONTINUOUS | common.ES_SYSTEM_REQUIRED
        assert execution_state() == common.ES_CONTINUOUS | common.ES_SYSTEM_REQUIRED  # the inner exit keeps the outer
    assert execution_state() == before


def test_keep_awake_restores_after_an_exception():
    before = execution_state()
    with pytest.raises(ZeroDivisionError):
        with common.keep_awake():
            raise ZeroDivisionError
    assert execution_state() == before


def test_keep_awake_is_a_no_op_elsewhere(monkeypatch):
    before = execution_state()
    monkeypatch.setattr(sys, "platform", "linux")
    with common.keep_awake():
        assert execution_state() == before


# ---- cpu_slots ------------------------------------------------------------------


def test_cpu_slots_takes_the_slots_and_gives_them_back():
    with common.cpu_slots(2) as slots:
        assert slots == [0, 1]
        assert slots_taken() == [0, 1]
    assert slots_taken() == []
    with common.cpu_slots(1) as slots:
        assert slots == [0]


def test_cpu_slots_holds_keep_awake():
    before = execution_state()
    with common.cpu_slots(1):
        assert execution_state() & common.ES_SYSTEM_REQUIRED
    assert execution_state() == before


def test_cpu_slots_waits_for_a_slot_another_process_holds(monkeypatch):
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    body = """
    from tests._infra import locks
    with locks.acquire_slots(locks.N_SLOTS, timeout=30):
        print("held", flush=True)
        sys.stdin.readline()
    """
    with Holder(body):
        with pytest.raises(locks.LockTimeout):
            with common.cpu_slots(1):
                pytest.fail("got a slot while another process held them all")
    with common.cpu_slots(1) as slots:
        assert slots == [0]


def test_cpu_slots_waits_while_perf_is_pending(monkeypatch):
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    locks.perf_flag_path().write_text(str(os.getpid()))
    try:
        with pytest.raises(locks.LockTimeout):
            with common.cpu_slots(1):
                pytest.fail("got a slot while perf was pending")
        assert slots_taken() == []
    finally:
        locks.perf_flag_path().unlink()
    with common.cpu_slots(1):
        pass


def test_cpu_slots_limits_threads_and_restores_them():
    before = (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads())
    assert len(before[2]) == 2, "expected numpy's and scipy's OpenBLAS"
    assert before[1] != 2 and set(before[2]) != {2}  # 2 must be a change for this to prove anything
    with common.cpu_slots(2):
        assert scipy.fft.get_workers() == 2
        assert optray_fft.fft_threads() == 2
        assert blas_threads() == [2, 2]
    assert (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads()) == before


def test_cpu_slots_limit_really_bounds_split_work():
    threads = set()

    def task(i: int) -> int:
        threads.add(threading.get_ident())
        time.sleep(0.1)
        return i

    with common.cpu_slots(2):
        assert optray_fft.thread_map(task, list(range(8))) == list(range(8))
    assert 1 <= len(threads) <= 2
    threads.clear()
    assert optray_fft.thread_map(task, list(range(8))) == list(range(8))  # the same work without the limit
    assert len(threads) > 2


def test_cpu_slots_cleans_up_after_an_exception():
    before = (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads(), execution_state())
    with pytest.raises(ZeroDivisionError):
        with common.cpu_slots(2):
            raise ZeroDivisionError
    assert slots_taken() == []
    assert (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads(), execution_state()) == before
    with common.cpu_slots(2):  # not stuck in the "already held" state
        pass


@pytest.mark.parametrize("n", [0, -1, 4, 6])
def test_cpu_slots_n_is_limited_to_three(n):
    with pytest.raises(ValueError, match="1..3"):
        with common.cpu_slots(n):
            pytest.fail("entered")


def test_cpu_slots_inside_cpu_slots_fails_at_once_instead_of_waiting_for_itself():
    with common.cpu_slots(1):
        with pytest.raises(RuntimeError, match="inside cpu_slots"):
            with common.cpu_slots(1):
                pytest.fail("entered")
        assert slots_taken() == [0]
    assert slots_taken() == []


def test_cpu_slots_inside_gpu_exclusive_fails_at_once():
    with common.gpu_exclusive():
        with pytest.raises(RuntimeError, match="inside gpu_exclusive"):
            with common.cpu_slots(1):
                pytest.fail("entered")


def test_inherited_slots_comes_from_the_parent_or_the_pytest_session(monkeypatch):
    leave_pytest(monkeypatch)
    assert REAL_INHERITED_SLOTS() == 0
    monkeypatch.setenv(common._SLOTS_ENV, "2")
    assert REAL_INHERITED_SLOTS() == 2
    monkeypatch.delenv(common._SLOTS_ENV)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "t (call)")
    assert REAL_INHERITED_SLOTS() == 1
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    assert REAL_INHERITED_SLOTS() == 1


def test_cpu_slots_under_pytest_takes_no_slot_and_uses_what_the_session_holds(monkeypatch):
    monkeypatch.setattr(common, "_inherited_slots", REAL_INHERITED_SLOTS)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "t (call)")
    with common.cpu_slots(3) as slots:
        assert slots == []
        assert slots_taken() == []
        assert optray_fft.fft_threads() == 1 and scipy.fft.get_workers() == 1


def test_child_of_a_slot_holder_does_not_wait_for_its_parent():
    body = """
    with common.cpu_slots(2) as slots:
        print(slots)
    """
    with common.cpu_slots(2):
        assert os.environ[common._SLOTS_ENV] == "2"
        child = run_py(body, OPTRAY_LOCK_TIMEOUT="1")
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == "[]"
        # Negative control: without the exported hint the child waits for slots its own parent holds.
        stuck = run_py(body, common._SLOTS_ENV, OPTRAY_LOCK_TIMEOUT="1")
        assert stuck.returncode != 0 and "LockTimeout" in stuck.stderr
    assert common._SLOTS_ENV not in os.environ


# ---- gpu_exclusive --------------------------------------------------------------


def test_gpu_exclusive_holds_the_lock_and_is_re_entrant():
    before = execution_state()
    with common.gpu_exclusive():
        assert taken(locks.gpu_lock())
        assert execution_state() & common.ES_SYSTEM_REQUIRED
        with common.gpu_exclusive():
            assert taken(locks.gpu_lock())
        assert taken(locks.gpu_lock())  # the inner exit keeps it
    assert not taken(locks.gpu_lock())
    assert execution_state() == before
    assert common._held.gpu == 0


def test_gpu_exclusive_waits_for_another_process(monkeypatch):
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    body = """
    with common.gpu_exclusive():
        print("held", flush=True)
        sys.stdin.readline()
    """
    with Holder(body):
        assert taken(locks.gpu_lock())
        with pytest.raises(locks.LockTimeout):
            with common.gpu_exclusive():
                pytest.fail("got the GPU while another process held it")
        assert common._held.gpu == 0
    with common.gpu_exclusive():
        pass


def test_gpu_exclusive_waits_while_perf_is_pending(monkeypatch):
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    locks.perf_flag_path().write_text(str(os.getpid()))
    try:
        with pytest.raises(locks.LockTimeout):
            with common.gpu_exclusive():
                pytest.fail("got the GPU while perf was pending")
    finally:
        locks.perf_flag_path().unlink()


def test_gpu_exclusive_with_slots_held_does_not_deadlock_with_a_waiting_perf_runner(monkeypatch):
    """The perf runner sets its flag and waits for our slot; waiting for that flag here would hold both up for hours."""
    finished = threading.Event()

    def perf() -> None:
        with locks.acquire_perf_exclusive(timeout=20):
            finished.set()

    with common.cpu_slots(1):
        runner = threading.Thread(target=perf)
        runner.start()
        deadline = time.monotonic() + 20
        while not locks.perf_pending() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert locks.perf_pending()
        monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "2")  # a wrong wait fails here quickly
        with common.gpu_exclusive():
            assert taken(locks.gpu_lock())
        assert not finished.is_set()  # it is still waiting for our slot
    runner.join(timeout=30)
    assert finished.is_set()


def test_gpu_exclusive_under_pytest_does_not_wait_for_a_pending_perf(monkeypatch):
    """The session holds a slot the perf runner waits for, the same deadlock as above."""
    monkeypatch.setattr(common, "_inherited_slots", REAL_INHERITED_SLOTS)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "t (call)")
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    locks.perf_flag_path().write_text(str(os.getpid()))
    try:
        with common.gpu_exclusive():
            assert taken(locks.gpu_lock())
    finally:
        locks.perf_flag_path().unlink()


def test_child_of_an_official_section_does_not_wait_for_its_parent(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    body = """
    with common.cpu_slots(2) as slots, common.gpu_exclusive():
        print(slots)
    """
    with common.timed_section():
        child = run_py(body, "OPTRAY_BENCH_OFFICIAL", OPTRAY_LOCK_TIMEOUT="1")
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "[]"
    assert common._SLOTS_ENV not in os.environ


def test_gpu_exclusive_serializes_threads_of_one_process():
    entered = threading.Event()
    with common.gpu_exclusive():

        def other() -> None:
            with common.gpu_exclusive():
                entered.set()

        thread = threading.Thread(target=other)
        thread.start()
        assert not entered.wait(0.3)
    thread.join(timeout=30)
    assert entered.is_set()


def test_gpu_exclusive_inside_cpu_slots_is_the_allowed_order():
    with common.cpu_slots(1), common.gpu_exclusive():
        assert slots_taken() == [0] and taken(locks.gpu_lock())


def test_child_of_a_gpu_holder_does_not_wait_for_its_parent():
    body = """
    with common.gpu_exclusive():
        print("in")
    """
    with common.gpu_exclusive():
        child = run_py(body, OPTRAY_LOCK_TIMEOUT="1")
        assert child.returncode == 0, child.stderr
        stuck = run_py(body, common._GPU_ENV, OPTRAY_LOCK_TIMEOUT="1")
        assert stuck.returncode != 0 and "LockTimeout" in stuck.stderr
    assert common._GPU_ENV not in os.environ


# ---- timed_section --------------------------------------------------------------


def test_provisional_section_takes_no_exclusive_lock():
    gpu = locks.gpu_lock()
    assert gpu.try_acquire()
    try:
        with locks.acquire_slots(locks.N_SLOTS, timeout=1):  # every lock is busy, and it still goes in at once
            with common.timed_section(gpu=True) as record:
                assert record.official is False
                assert not locks.perf_pending()
    finally:
        gpu.release()
    assert record.cpu_other_before is None and record.cpu_other_after is None


def test_official_section_owns_the_machine_and_records_hygiene(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    before = execution_state()
    with common.timed_section() as record:
        assert record.official is True
        assert slots_taken() == list(range(locks.N_SLOTS))
        assert taken(locks.archive_lock())
        assert locks.perf_pending()
        assert not taken(locks.gpu_lock())  # not asked for
        assert record.cpu_other_before == FAST_CPU and record.cpu_other_after is None
        assert execution_state() & common.ES_SYSTEM_REQUIRED
    assert record.cpu_other_after == FAST_CPU
    assert record.lock_wait_s >= 0 and record.power["source"]
    assert slots_taken() == [] and not locks.perf_pending()
    assert execution_state() == before


def test_official_gpu_section_also_holds_the_gpu_lock(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    with common.timed_section(gpu=True) as record:
        assert record.gpu is True and taken(locks.gpu_lock())
    assert not taken(locks.gpu_lock())


def test_official_section_waits_for_running_lanes(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    body = """
    from tests._infra import locks
    with locks.acquire_slots(1, timeout=30):
        print("held", flush=True)
        sys.stdin.readline()
    """
    with Holder(body):
        with pytest.raises(locks.LockTimeout):
            with common.timed_section():
                pytest.fail("timed while another lane held a slot")
    assert not locks.perf_pending()
    assert common._held.perf is False and common._held.section is False


def test_official_gpu_section_waits_for_another_gpu_user(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "0.6")
    body = """
    with common.gpu_exclusive():
        print("held", flush=True)
        sys.stdin.readline()
    """
    with Holder(body):
        with pytest.raises(locks.LockTimeout):
            with common.timed_section(gpu=True):
                pytest.fail("timed while another lane held the GPU")
    assert slots_taken() == [] and not locks.perf_pending()


@pytest.mark.parametrize("official", [True, False])
@pytest.mark.parametrize("gpu", [True, False])
def test_the_documented_nesting_works_in_both_modes(monkeypatch, official, gpu):
    if official:
        monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    with common.timed_section(gpu=gpu) as record:
        with common.cpu_slots(3):
            with common.gpu_exclusive():
                with record.sample():
                    assert taken(locks.gpu_lock())
    assert len(record.samples_ms) == 1
    assert not taken(locks.gpu_lock()) and slots_taken() == []


@pytest.mark.parametrize("official", [True, False])
@pytest.mark.parametrize(
    "outer, name",
    [
        (lambda: common.cpu_slots(1), "cpu_slots"),
        (lambda: common.gpu_exclusive(), "gpu_exclusive"),
        (lambda: common.timed_section(), "timed_section"),
    ],
)
def test_a_wrong_nesting_fails_in_the_provisional_run_too(monkeypatch, official, outer, name):
    """Otherwise the mistake would appear only in the official drain, as a wait for this process's own locks."""
    if official:
        monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    with outer():
        with pytest.raises(RuntimeError, match=f"timed_section inside {name}"):
            with common.timed_section():
                pytest.fail("entered")
    assert common._held.section is False and common._held.slots is False and common._held.gpu == 0


def test_cpu_slots_inside_an_official_section_limits_nothing(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    before = (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads())
    with common.timed_section():
        with common.cpu_slots(1) as slots:
            assert slots == []
            assert (scipy.fft.get_workers(), optray_fft.fft_threads(), blas_threads()) == before


def test_cpu_slots_inside_a_provisional_section_takes_real_slots():
    with common.timed_section():
        with common.cpu_slots(2) as slots:
            assert slots == [0, 1] and optray_fft.fft_threads() == 2


def test_official_section_under_pytest_fails_at_once(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    monkeypatch.setattr(common, "_inherited_slots", REAL_INHERITED_SLOTS)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "t (call)")
    with pytest.raises(RuntimeError, match="official timing"):
        with common.timed_section():
            pytest.fail("entered")
    assert common._held.section is False and not locks.perf_pending()


def test_sample_starts_from_cold_fft_caches():
    optray_fft.kernel_cache.get(("harness-test",), lambda: np.zeros(4))
    assert optray_fft.kernel_cache.info().entries >= 1
    with common.timed_section() as record:
        with record.sample():
            assert optray_fft.kernel_cache.info().entries == 0
            time.sleep(0.01)
    assert len(record.samples_ms) == 1 and record.samples_ms[0] > 0


def test_a_sample_that_raises_is_not_recorded():
    with common.timed_section() as record:
        with pytest.raises(ZeroDivisionError):
            with record.sample():
                raise ZeroDivisionError
    assert record.samples_ms == []


def test_timing_has_the_documented_fields():
    with common.timed_section() as record:
        pass
    samples = [float(i) for i in range(1, 21)]
    timing = record.timing(samples, build_ms=5.0)
    assert timing["official"] is False
    assert timing["samples_ms"] == samples
    assert timing["p95_ms"] == pytest.approx(np.percentile(samples, 95)) and timing["p95_ms"] == pytest.approx(19.05)
    assert timing["max_ms"] == 20.0 and timing["median_ms"] == 10.5
    assert timing["build_ms"] == 5.0
    assert timing["cpu_other_before"] is None
    empty = record.timing()
    assert empty["samples_ms"] == [] and empty["p95_ms"] is None and empty["max_ms"] is None
    common.write_result("E3", "합격", "요약", [PASSING], timing=timing, **GOOD)
    assert common.read_result("E3")["timing"]["p95_ms"] == pytest.approx(19.05)


def test_official_timing_goes_into_a_result(monkeypatch):
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    with common.timed_section() as record:
        with record.sample():
            pass
    timing = record.timing()
    assert timing["official"] is True
    common.write_result("E3", "합격", "요약", [PASSING], timing=timing, **GOOD)
    saved = common.read_result("E3")
    assert saved["timing"]["official"] is True and saved["env"]["official"] is True
    assert saved["timing"]["cpu_other_before"] == FAST_CPU and saved["timing"]["cpu_other_after"] == FAST_CPU
    monkeypatch.delenv("OPTRAY_BENCH_OFFICIAL")
    with pytest.raises(ValueError, match="official"):  # a lane cannot claim it
        common.write_result("E3", "합격", "요약", [PASSING], timing=timing, **GOOD)


# ---- checkpoint -----------------------------------------------------------------


def test_checkpoint_stores_and_finds_by_parameters(tmp_path):
    ckpt = common.checkpoint("E1x")
    params = {"w_mm": 1.0, "route": "asm", "n": 512}
    assert ckpt.get(params) is None and ckpt.get(params, "없음") == "없음" and params not in ckpt
    assert ckpt.put(params, {"err": np.float64(1e-9), "grid": np.arange(2)}) == {"err": 1e-9, "grid": [0, 1]}
    assert params in ckpt and len(ckpt) == 1
    assert ckpt.get(params) == {"err": 1e-9, "grid": [0, 1]}
    assert ckpt.path == tmp_path / "ckpt" / "E1x.jsonl"
    assert common.checkpoint("E1x") is ckpt  # one view per experiment in a process


def test_checkpoint_key_ignores_order_and_numpy_but_not_values():
    ckpt = common.checkpoint("E1x")
    ckpt.put({"a": 1, "b": 0.5, "c": [1, 2]}, "값")
    assert ckpt.get({"c": (1, 2), "b": np.float64(0.5), "a": np.int64(1)}) == "값"
    assert ckpt.get({"a": 1, "b": 0.5, "c": [1, 3]}) is None  # a changed parameter is a miss
    assert ckpt.get({"a": 2, "b": 0.5, "c": [1, 2]}) is None
    assert ckpt.get({"a": 1, "b": 0.5}) is None
    assert ckpt.get({"a": 1.0, "b": 0.5, "c": [1, 2]}) is None


def test_param_hash_is_pinned():
    """The hash must not change between runs or Python processes, or a restart would lose every case."""
    expected = hashlib.sha256(b'{"a":1,"b":[1.5,"x"],"c":{"d":null}}').hexdigest()
    assert common.param_hash({"c": {"d": None}, "b": [1.5, "x"], "a": 1}) == expected


@pytest.mark.parametrize("key", [{"a": {1, 2}}, {"a": object()}, {"a": 1 + 2j}, {(1, 2): 3}])
def test_a_key_that_is_not_json_data_is_refused(key):
    with pytest.raises(TypeError):
        common.param_hash(key)


def test_checkpoint_survives_a_restart_and_a_hard_exit():
    done = run_py(
        """
        import os
        ckpt = common.checkpoint("E1x")
        ckpt.put({"i": 1}, 1.5)
        ckpt.put({"i": 2}, [2, "둘"])
        ckpt.put({"i": 3}, float("nan"))
        os._exit(9)
        """,
        PYTHONHASHSEED="1",
    )
    assert done.returncode == 9, done.stderr
    done = run_py(
        """
        import json, math
        ckpt = common.checkpoint("E1x")
        print(json.dumps([ckpt.get({"i": 1}), ckpt.get({"i": 2}), len(ckpt), math.isnan(ckpt.get({"i": 3}))]))
        """,
        PYTHONHASHSEED="2",
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [1.5, [2, "둘"], 3, True]


def test_checkpoint_ignores_a_line_cut_by_a_crash_and_stays_appendable(tmp_path):
    path = tmp_path / "ckpt" / "E1x.jsonl"
    first = common.Checkpoint("E1x", path)
    first.put({"i": 1}, "하나")
    first.put({"i": 2}, "둘")
    data = path.read_bytes()
    path.write_bytes(data[: data.rindex("둘".encode()) + 1])  # the crash cuts the last line inside a Korean character

    second = common.Checkpoint("E1x", path)
    assert len(second) == 1 and second.bad_lines == 1
    assert second.get({"i": 1}) == "하나"
    assert second.get({"i": 2}) is None  # that case just runs again
    second.put({"i": 2}, "다시")

    third = common.Checkpoint("E1x", path)
    assert third.bad_lines == 1, "the new line was glued to the cut one"
    assert third.get({"i": 1}) == "하나" and third.get({"i": 2}) == "다시"


@pytest.mark.parametrize("line", [b"[1, 2]\n", b'{"key": "x"}\n', b"\xff\xfe\n", b"null\n", b'"text"\n'])
def test_checkpoint_ignores_a_line_that_is_no_entry(tmp_path, line):
    path = tmp_path / "ckpt" / "E1x.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(line)
    ckpt = common.Checkpoint("E1x", path)
    assert len(ckpt) == 0 and ckpt.bad_lines == 1


def test_checkpoint_last_value_wins_and_clear_forgets(tmp_path):
    ckpt = common.Checkpoint("E1x", tmp_path / "ckpt" / "E1x.jsonl")
    ckpt.put({"i": 1}, "옛값")
    ckpt.put({"i": 1}, "새값")
    assert common.Checkpoint("E1x", ckpt.path).get({"i": 1}) == "새값"
    ckpt.clear()
    assert ckpt.get({"i": 1}) is None and not ckpt.path.exists()
    assert common.Checkpoint("E1x", ckpt.path).get({"i": 1}) is None


def test_checkpoint_folder_is_per_worktree_and_per_mode(monkeypatch, tmp_path):
    monkeypatch.delenv("OPTRAY_BENCH_CKPT_DIR")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    folder = tmp_path / "local" / "optray" / "bench_p0" / "ckpt" / common.REPO.name
    assert common.checkpoint("E1x").path == folder / "E1x.jsonl"
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    assert common.checkpoint("E1x").path == folder / "E1x.quick.jsonl"
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    assert common.checkpoint("E1x").path == folder / "E1x.quick.official.jsonl"
    monkeypatch.delenv("OPTRAY_BENCH_QUICK")
    assert common.checkpoint("E1x").path == folder / "E1x.official.jsonl"


def test_a_real_run_never_reads_quick_or_official_values(monkeypatch):
    common.checkpoint("E1x").put({"i": 1}, "real")
    for name in ("OPTRAY_BENCH_QUICK", "OPTRAY_BENCH_OFFICIAL"):
        monkeypatch.setenv(name, "1")
        assert common.checkpoint("E1x").get({"i": 1}) is None
        common.checkpoint("E1x").put({"i": 2}, "marked")
        monkeypatch.delenv(name)
    assert common.checkpoint("E1x").get({"i": 2}) is None
    assert common.checkpoint("E1x").get({"i": 1}) == "real"


def test_result_records_what_came_from_a_checkpoint(tmp_path):
    path = tmp_path / "ckpt" / "E1prov.jsonl"
    earlier = common.Checkpoint("E1prov", path)
    earlier._commit = "old-commit"
    earlier.put({"i": 1}, 1.0)
    common._checkpoints.pop(path, None)
    ckpt = common.checkpoint("E1prov")
    assert ckpt.get({"i": 1}) == 1.0
    ckpt.put({"i": 2}, 2.0)
    data = json.loads(common.write_result("E1x", "미완료", "요약", []).read_text(encoding="utf-8"))
    info = data["env"]["checkpoints"]["E1prov.jsonl"]
    assert info == {"entries": 2, "hits": 1, "puts": 1, "hit_commits": ["old-commit"]}


# ---- zmx_path -------------------------------------------------------------------


def test_zmx_path_exact_name_any_case():
    expected = common.REPO / "tests" / "data" / "zmx" / "LA1131.zmx"
    for name in ("LA1131.zmx", "la1131.zmx", "La1131.ZMX"):
        path = common.zmx_path(name)
        assert path == expected and path.name == "LA1131.zmx"  # the real spelling, also on this file system
        assert path.is_file()


@pytest.mark.parametrize("name", ["LA1131", "LA1131.zm", "A1131.zmx", "LA1131.zmx ", "", "NOPE.zmx"])
def test_zmx_path_is_not_a_search(name):
    with pytest.raises(FileNotFoundError):
        common.zmx_path(name)


@pytest.mark.parametrize("name", ["../LA1131.zmx", "sub/LA1131.zmx", "sub\\LA1131.zmx", "C:LA1131.zmx"])
def test_zmx_path_takes_a_bare_name(name):
    with pytest.raises(ValueError, match="bare file name"):
        common.zmx_path(name)


def test_zmx_path_does_not_look_into_subfolders(monkeypatch, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.zmx").write_text("x", encoding="utf-8")
    (tmp_path / "top.zmx").write_text("x", encoding="utf-8")
    monkeypatch.setattr(common, "ZMX_DIR", tmp_path)
    assert common.zmx_path("TOP.ZMX") == tmp_path / "top.zmx"
    with pytest.raises(FileNotFoundError):
        common.zmx_path("deep.zmx")
    with pytest.raises(FileNotFoundError):
        common.zmx_path("sub")


# ---- run_all --------------------------------------------------------------------

EXPECTED_REGISTRY = {
    "E1a": "e1_a_geometry.py",
    "E1b": "e1_b_parity.py",
    "E1c": "e1_c_phase_closure.py",
    "E1d": "e1_d_two_arm.py",
    "E1e": "e1_e_lens_arm.py",
    "E1f": "e1_f_reverse.py",
    "E1g": "e1_g_ideal_lens.py",
    "E1h": "e1_h_stop.py",
    "E1i": "e1_i_cyl45.py",
    "E2.S-T": "e2_samples.py",
    "E2.S-S": "e2_samples.py",
    "E2.S-D": "e2_samples.py",
    "E2.S-L": "e2_samples.py",
    "E2.S-L-B": "e2_samples.py",
    "E2.S-TS": "e2_samples.py",
    "E2x.S-EV": "e2_samples.py",
    "E2x.S-W": "e2_samples.py",
    "E2x.S-LI": "e2_samples.py",
    "E2x.S-EV-lowtilt": "e2_samples.py",
    "E2x.S-W-lowtilt": "e2_samples.py",
    "E3": "e3_preview.py",
    "E4": "e4_view.py",
    "E5": "e5_sag.py",
    "E6": "e6_nonseq.py",
    "E7": "e7_vector.py",
    "E8": "e8_step.py",
    "E9": "e9_f64.py",
}
RECORD_RUN = f"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, {str(BENCH_P0)!r})
import common

record = {{"exp": Path(sys.argv[0]).name, "argv": sys.argv[1:], "cwd": os.getcwd()}}
for name in ("OPTRAY_BENCH_QUICK", "OPTRAY_BENCH_OFFICIAL"):
    record[name] = os.environ.get(name)
with open(os.environ["RECORD_FILE"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(record) + "\\n")
"""


def fake_experiment(folder: Path, script: str, body: str = "") -> None:
    (folder / script).write_text(RECORD_RUN + textwrap.dedent(body), encoding="utf-8")


def records_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def scripts(tmp_path, monkeypatch):
    folder = tmp_path / "scripts"
    folder.mkdir()
    monkeypatch.setenv("RECORD_FILE", str(tmp_path / "runs.jsonl"))
    return folder


def test_registry_is_exactly_the_sheet():
    assert {e.exp: e.script for e in run_all.REGISTRY} == EXPECTED_REGISTRY
    assert len(run_all.REGISTRY) == len(EXPECTED_REGISTRY)
    for entry in run_all.REGISTRY:
        if entry.script == "e2_samples.py":
            assert entry.args == ("--scene", entry.exp.split(".", 1)[1]) and entry.timed_args == ("--timed",)
        else:
            assert entry.args == () and entry.timed_args == ()
        assert entry.gating is not entry.exp.startswith("E2x.")


@pytest.mark.parametrize(
    "only, expected",
    [
        (None, list(EXPECTED_REGISTRY)),
        (["E1a"], ["E1a"]),
        (["E3", "E1a"], ["E1a", "E3"]),
        (["E1a,E3"], ["E1a", "E3"]),
        (["E2.S-L"], ["E2.S-L"]),
        (["E2"], ["E2.S-T", "E2.S-S", "E2.S-D", "E2.S-L", "E2.S-L-B", "E2.S-TS"]),
        (["E2x"], ["E2x.S-EV", "E2x.S-W", "E2x.S-LI", "E2x.S-EV-lowtilt", "E2x.S-W-lowtilt"]),
    ],
)
def test_only_selects_in_registry_order(only, expected):
    assert [e.exp for e in run_all.select(run_all.REGISTRY, only)] == expected


def test_quick_with_nothing_there_marks_everything_not_run(scripts, capsys, tmp_path):
    assert run_all.main(["--quick"], scripts_dir=scripts) == 0
    output = capsys.readouterr().out
    table = [line for line in output.splitlines() if line.split() and line.split()[0] in EXPECTED_REGISTRY]
    assert len(table) == len(EXPECTED_REGISTRY)
    assert all(line.split()[1:3] == [common.NOT_RUN, common.NOT_RUN] for line in table)
    report = (tmp_path / "results" / "report_tables.md").read_text(encoding="utf-8")
    assert all(f"| {exp}" in report for exp in EXPECTED_REGISTRY)
    assert report.count(f"| {common.NOT_RUN} |") == len(EXPECTED_REGISTRY)
    assert "quick 실행" in report
    assert not (tmp_path / "runs.jsonl").exists()


def test_the_real_cli_parses(tmp_path):
    done = subprocess.run(
        [sys.executable, str(BENCH_P0 / "run_all.py"), "--help"],
        cwd=tmp_path,
        env=child_env(),
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "--only" in done.stdout and "--quick" in done.stdout and "--timed" in done.stdout


def test_unknown_only_is_an_error_not_an_empty_run(scripts, capsys):
    with pytest.raises(SystemExit) as caught:
        run_all.main(["--only", "E1z"], scripts_dir=scripts)
    assert caught.value.code == 2
    assert "E1z" in capsys.readouterr().err


def test_children_run_as_scripts_and_only_the_named_ones(scripts, tmp_path):
    fake_experiment(scripts, "e1_a_geometry.py")
    fake_experiment(scripts, "e1_b_parity.py")
    assert run_all.main(["--only", "E1a"], scripts_dir=scripts) == 0
    runs = records_of(tmp_path / "runs.jsonl")
    assert [r["exp"] for r in runs] == ["e1_a_geometry.py"]
    assert Path(runs[0]["cwd"]) == common.REPO
    assert runs[0]["OPTRAY_BENCH_QUICK"] is None and runs[0]["OPTRAY_BENCH_OFFICIAL"] is None


def test_quick_and_timed_reach_each_child(scripts, tmp_path, monkeypatch):
    fake_experiment(scripts, "e1_a_geometry.py")
    fake_experiment(scripts, "e2_samples.py")
    assert run_all.main(["--only", "E1a", "E2.S-T"], scripts_dir=scripts) == 0
    assert run_all.main(["--only", "E1a", "E2.S-T", "--quick"], scripts_dir=scripts) == 0
    monkeypatch.delenv("OPTRAY_BENCH_QUICK")
    assert run_all.main(["--only", "E1a", "E2.S-T", "--timed"], scripts_dir=scripts) == 0
    runs = records_of(tmp_path / "runs.jsonl")
    assert [(r["OPTRAY_BENCH_QUICK"], r["OPTRAY_BENCH_OFFICIAL"]) for r in runs] == [
        (None, None),
        (None, None),
        ("1", None),
        ("1", None),
        (None, "1"),
        (None, "1"),
    ]
    assert [r["argv"] for r in runs if r["exp"] == "e2_samples.py"] == [
        ["--scene", "S-T"],
        ["--scene", "S-T"],
        ["--scene", "S-T", "--timed"],
    ]
    assert [r["argv"] for r in runs if r["exp"] == "e1_a_geometry.py"] == [[], [], []]


def test_official_is_not_inherited_without_timed(scripts, tmp_path, monkeypatch):
    fake_experiment(scripts, "e1_a_geometry.py")
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    assert run_all.main(["--only", "E1a"], scripts_dir=scripts) == 0
    assert records_of(tmp_path / "runs.jsonl")[0]["OPTRAY_BENCH_OFFICIAL"] is None


def test_timed_drain_end_to_end(scripts, monkeypatch, capsys):
    """A child that is really an official measurement, with the session's slots out of the way (private lock dir)."""
    leave_pytest(monkeypatch)
    fake_experiment(
        scripts,
        "e3_preview.py",
        """
        from tests._infra import locks

        with common.timed_section() as rec:
            with common.cpu_slots(3) as slots:
                assert slots == []
                assert locks.perf_pending()
                with rec.sample():
                    pass
        common.write_result(
            "E3",
            "합격",
            "미리보기 시간 측정",
            [common.Criterion("p95", rec.timing()["p95_ms"], 200.0, "<=", unit="ms")],
            negative_controls=[{"name": "n", "expected": "e", "observed": "o", "ok": True}],
            checked_range="T1",
            timing=rec.timing(),
        )
        """,
    )
    assert run_all.main(["--only", "E3", "--timed"], scripts_dir=scripts) == 0
    saved = common.read_result("E3")
    assert saved["timing"]["official"] is True and len(saved["timing"]["samples_ms"]) == 1
    assert saved["env"]["official"] is True
    assert saved["timing"]["cpu_other_before"]["n_processes"] > 0  # the child's real measurement, not the stub
    assert "합격" in capsys.readouterr().out


def test_a_crash_is_reported_and_the_run_goes_on(scripts, tmp_path, capsys):
    fake_experiment(scripts, "e1_a_geometry.py", "sys.exit(7)\n")
    fake_experiment(scripts, "e1_c_phase_closure.py")
    assert run_all.main(["--only", "E1a", "E1b", "E1c"], scripts_dir=scripts) == 1
    output = capsys.readouterr().out
    assert "실패 (rc=7)" in output and common.NOT_RUN in output
    assert [r["exp"] for r in records_of(tmp_path / "runs.jsonl")] == ["e1_a_geometry.py", "e1_c_phase_closure.py"]


def test_an_old_verdict_is_not_shown_for_a_run_that_wrote_nothing(scripts, capsys):
    common.write_result("E1a", "합격", "이전 결과", [PASSING], **GOOD)
    fake_experiment(scripts, "e1_a_geometry.py")
    assert run_all.main(["--only", "E1a"], scripts_dir=scripts) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("E1a "))
    assert "결과 없음" in line and "합격" not in line


def test_a_new_verdict_is_shown(scripts, capsys):
    fake_experiment(
        scripts,
        "e1_a_geometry.py",
        """
        common.write_result("E1a", "미완료", "요약", [])
        """,
    )
    assert run_all.main(["--only", "E1a"], scripts_dir=scripts) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("E1a "))
    assert line.split()[1:3] == ["완료", "미완료"]


# ---- make_report ----------------------------------------------------------------


def report_of(*entries) -> str:
    return make_report.build_report(entries or run_all.REGISTRY, common.results_dir())


def section(report: str, heading: str) -> str:
    start = report.index(f"## {heading}")
    end = report.find("\n## ", start + 3)
    return report[start : None if end < 0 else end]


def edit_result(exp: str, change) -> None:
    path = common.result_path(exp)
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_report_collects_everything_the_sheet_lists(tmp_path):
    common.write_result(
        "E1a",
        "합격",
        "브리지 기하 일치",
        [
            common.Criterion("frame", 3e-12, 1e-11, "<=", case="mirror_fold", unit="mm", note="비고 내용"),
            common.Criterion("u L2", 2e-7, 1e-6, "<=", case="45-089"),
        ],
        proposals={"ac50.max_rel_l2_bridge": 4e-7},
        negative_controls=[{"name": "심은 기울기", "expected": "검출", "observed": "0.5", "ok": True}],
        checked_range={"파일": ["mirror_fold", "45-089"]},
        notes_ko=["첫 메모"],
    )
    common.write_result(
        "E6",
        "복구",
        "복구 한도 안",
        [FAILING, common.Criterion("복구 한도", 1e-8, 1e-6, "<=")],
        recovery=["상한을 측정의 2배로"],
        proposals={"ac25.max_pos_mm": 2e-8, "ac50.max_rel_l2_bridge": 9e-7},
        **GOOD,
    )
    common.write_result(
        "E3",
        "사용자 보고",
        "시간 초과",
        [common.Criterion("p95", 0.31, 0.2, "<=", unit="s")],
        timing={"official": False, "samples_ms": [300.0, 310.0], "p95_ms": 309.5, "max_ms": 310.0},
    )
    common.write_result("E2x.S-EV", "미완료", "진행 중", [])
    path = make_report.write_report(run_all.REGISTRY)
    assert path == tmp_path / "results" / "report_tables.md"
    report = path.read_text(encoding="utf-8")

    summary = section(report, "1.")
    assert "| E1a | 합격 | 브리지 기하 일치 | 2/2 | 1/1 |" in summary
    assert "| E6 | 복구 |" in summary and "| 1/2 |" in summary
    assert "| E3 | 사용자 보고 |" in summary and "잠정" in summary
    assert "| E2x.S-EV (비게이트) | 미완료 |" in summary
    assert f"| E9 | {common.NOT_RUN} |" in summary
    assert f"{common.NOT_RUN}: E1b" in report

    attention = section(report, "2.")
    assert "| E6 | 판정 | 복구 |" in attention and "| E3 | 판정 | 사용자 보고 |" in attention
    assert "ac25.max_pos_mm = 2e-08" in attention  # plan 393: AC-25 and AC-26 limits lead the report
    assert "E1a | 판정" not in attention

    criteria = section(report, "3.")
    assert "| frame | mirror_fold | 3e-12 | <= | 1e-11 | mm | 통과 | 비고 내용 |" in criteria
    assert "| 위치 |  | 1e-08 | <= | 1e-09 | mm | 불합격 |  |" in criteria
    assert "### E1a" in criteria and "### E9" not in criteria

    controls = section(report, "4.")
    assert "| E1a | 심은 기울기 | 검출 | 0.5 | 정상 |" in controls

    constants = section(report, "5.")
    assert "| ac25.max_pos_mm | 2e-08 | E6 |  |" in constants
    assert "| ac50.max_rel_l2_bridge | 4e-07, 9e-07 | E1a, E6 | 값 충돌 |" in constants

    notes = section(report, "6.")
    assert "| E6 | 복구 조치 | 상한을 측정의 2배로 |" in notes
    assert "점검 범위" in notes and "| E1a | 메모 | 첫 메모 |" in notes

    assert "| E3 | 잠정 | 2 | 309.5 | 310 |" in section(report, "7.")

    env = section(report, "8.")
    assert f"| E1a | {common.env_info()['git_commit'][:10]} |" in env
    assert f"| {np.__version__} |" in env and importlib.metadata.version("cadquery-ocp") in env and "optray" in env


def test_report_marks_a_missing_result_not_run_and_has_no_empty_tables():
    report = report_of()
    assert report.count(f"| {common.NOT_RUN} |") == len(EXPECTED_REGISTRY)
    assert section(report, "2.").strip().endswith("없음")
    assert section(report, "5.").strip().endswith("없음")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d["criteria"][0].update(passed=True, value=1.0), "passed가 값·한도와 맞지 않음"),
        (lambda d: d["criteria"][0].update(passed=False), "passed가 값·한도와 맞지 않음"),
        (lambda d: d["criteria"][0].update(value=1.0, passed=False), "합격인데 불합격"),
        (lambda d: d.update(verdict="pass"), "판정 단어 오류"),
        (lambda d: d.update(exp="E1b"), "파일 안의 exp"),
        (lambda d: d.update(negative_controls=[]), "음성 대조가 없음"),
        (lambda d: d["negative_controls"][0].update(ok=False), "실패한 음성 대조"),
        (lambda d: d.update(criteria=[]), "기준이 없음"),
        (lambda d: d.update(checked_range=None), "점검 범위가 없음"),
        (lambda d: d["env"].update(git_dirty=True), "커밋되지 않은 상태"),
        (lambda d: d["env"].update(optray_in_repo=False, optray_file="elsewhere"), "다른 곳에서 읽음: elsewhere"),
        (lambda d: d["env"].update(quick=True), "quick 결과"),
        (lambda d: d["env"].update(checkpoints={"E1a.jsonl": {"hit_commits": ["old"]}}), "이전 커밋의 값"),
        (lambda d: d.update(timing={"official": True, "power": {"source": "battery"}}), "배터리"),
        (lambda d: d["env"].update(git_commit=None), "커밋 기록이 없음"),
        (lambda d: d["env"].update(git_dirty=None), "커밋 기록이 없음"),
        (lambda d: d["env"].update(measured_from={"git_commit": "old", "git_dirty": True}), "재사용한 값이 커밋되지"),
        (lambda d: d["env"].update(measured_from={"git_commit": None, "git_dirty": False}), "재사용한 값의 커밋 기록"),
        (lambda d: d.update(timing={"official": False}), "공식 시간 측정 전"),
    ],
)
def test_report_names_a_result_that_contradicts_itself(change, message):
    common.write_result("E1a", "합격", "요약", [PASSING], **GOOD)
    edit_result("E1a", lambda d: d["env"].update(git_dirty=False, optray_in_repo=True))
    edit_result("E1a", change)
    assert message in section(report_of(), "2.")


def test_an_official_run_keeps_where_its_inherited_numbers_were_measured(monkeypatch):
    common.write_result("E5", "합격", "요약", [PASSING], **GOOD)
    edit_result("E5", lambda d: d["env"].update(git_commit="measured", git_dirty=False, time_utc="then"))
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")
    common.write_result("E5", "합격", "요약", [PASSING], **GOOD)
    first = common.read_result("E5")["env"]["measured_from"]
    assert first == {"git_commit": "measured", "git_dirty": False, "official": False, "time_utc": "then"}
    common.write_result("E5", "합격", "요약", [PASSING], **GOOD)  # a second drain: still the first run's numbers
    assert common.read_result("E5")["env"]["measured_from"] == first


def test_a_provisional_run_records_no_inherited_source():
    common.write_result("E5", "합격", "요약", [PASSING], **GOOD)
    common.write_result("E5", "합격", "요약", [PASSING], **GOOD)
    assert "measured_from" not in common.read_result("E5")["env"]


def test_report_lists_results_outside_the_registry():
    common.write_result("E2.core", "합격", "구동기 증명", [PASSING], **GOOD)
    common.write_result("E2x.answers", "미완료", "답", [FAILING])
    common.write_detail("E2.core", {"rows": []})
    extra = section(report_of(), "9.")
    assert "| E2.core | 합격 | 구동기 증명 | 1/1 |" in extra
    assert "| E2x.answers | 미완료 | 답 | 0/1 |" in extra
    assert "detail" not in extra


def test_report_has_nothing_to_say_about_a_clean_pass():
    common.write_result("E1a", "합격", "요약", [PASSING], **GOOD)
    edit_result("E1a", lambda d: d["env"].update(git_dirty=False, optray_in_repo=True))
    assert section(report_of(), "2.").strip().endswith("없음")


def test_report_names_a_recovery_without_an_action():
    common.write_result("E1a", "복구", "요약", [PASSING], recovery=["조치"], **GOOD)
    edit_result("E1a", lambda d: d.update(recovery=[]))
    assert "복구인데 조치 기록이 없음" in section(report_of(), "2.")


@pytest.mark.parametrize("text", ["{ not json", "[1, 2]", ""])
def test_report_survives_a_broken_result_file(text):
    path = common.result_path("E1a")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    report = report_of()
    assert "| E1a | 결과 손상 |" in section(report, "1.")
    assert "읽을 수 없음" in section(report, "2.") or "객체가 아님" in section(report, "2.")


def test_report_cells_stay_in_one_table_row():
    common.write_result(
        "E1a",
        "미완료",
        "파이프 | 포함",
        [common.Criterion("a|b", 1.0, 2.0, "<=", note="줄\n바꿈")],
    )
    criteria = section(report_of(), "3.")
    assert "a\\|b" in criteria and "줄 바꿈" in criteria
    assert "파이프 \\| 포함" in section(report_of(), "1.")


def test_quick_report_says_so(monkeypatch):
    assert "quick 실행" not in report_of()
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    assert "quick 실행" in report_of()
