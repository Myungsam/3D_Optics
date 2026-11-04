"""부품 가져오기의 무거운 부분을 UI 스레드 밖에서 (v0.7 M3, M1 리뷰 M6 이월, v0.18 거친 메시 먼저).

`prepare_parts`는 `app/workers.py`의 `JobRunner` 작업 함수다(Qt·VTK 없음). 부품마다
1. STEP 삼각화: 전체 메시 캐시에 있으면 v0.17 그대로 읽는다. 없으면 **메시 자식**(`app/mesh_child.py --staged`, OCP가 GIL을
   쥐고 수 초씩 돌아 스레드로는 UI가 멈춘다)이 먼저 쓰는 **거친 캐시**를 50 ms마다 기다리고(취소 확인), 그 거친 몸체로
2. `placement.load_part(body=거친 몸체, coarse=True)`: ZMX 변환·잠정 STEP 정렬. 자식이 실패했는데 ZMX가 있으면 STEP을
   빼고 렌즈만 만든다(안내 줄) — STEP만 있으면 그 부품은 실패
3. 간섭 BVH(`placement.collision_body`, 거친 몸체는 거친 BVH만)
를 하고 `PreparedPart(lod="coarse", key)`를 돌려준다. 씬에 넣기·놓기·액터는 메인 스레드가 결과를 받아서 한다
(`MainWindow.on_import_finished`) — 곧바로 고르고 옮길 수 있다. 자식은 거친 캐시 뒤 우선순위를 낮추고 차례를 기다렸다가
정밀 메시를 만든다. 메인 스레드가 낸 **정밀 작업**(`refine_part`, 자기 작업 스레드)이 그 자식을 기다려(없으면 `--fine-only`를
띄워) 정밀 몸체·정렬·간섭 BVH(`RefinedLod`)를 돌려주면 메인 스레드가 바꿔 끼운다.

메시 자식 장부 (`MeshChildRegistry`, Qt 없음, 창이 하나 가진다)
- 자식은 (STEP sha256, 메시 설정 키)마다 하나다. 같은 STEP을 또 가져오면 살아 있는 자식에 붙는다(중복 없음). 거친 몸체도
  키마다 하나만 만든다(`coarse_body`) — 따로 가져온 두 항목이 같은 객체를 쓴다
- 소유: 가져오기 작업(`("import", 작업 번호)`)과 정밀 작업(`("refine", 작업 번호)`)이 키를 잡는다. 결과 값에 소유를 싣지 않는다 —
  메인 스레드가 결과를 받으면(취소·실패·버림 포함) 놓는다. 아무도 잡지 않은 살아 있는 자식은 죽인다
- 정밀 단계는 한 번에 자식 하나: `<cache_dir>/<token>.go`를 먼저 띄운 순서대로 하나씩 만들고, 앞 자식이 끝나야 다음 것을 만든다
- `kill`·`kill_all`은 프로세스를 죽이고(실행기와 실제 인터프리터, 기다림 상한 있음) 그 자식의 임시 파일(`*.<pid>-*.tmp.npz`·
  `*.<pid>-*.tmp`)·stderr·go·pid 파일을 잠금 밖에서 지운다. `kill_all`은 세대를 올려 지난 작업이 뒤늦게 자식을 띄우지 못하게 한다.
  `forget`·`forget_all`은 바꿔 끼운 키·지난 씬의 거친 몸체와 끝난 자식 기록을 놓는다. `spawned`·`children_spawned`는 검사용

메시 캐시 폴더가 없으면(설정에서 끈 경우) 1을 건너뛰고 2가 스레드에서 v0.17처럼 전부 삼각화한다(UI가 잠깐 멈출 수 있다).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import zmx_optics3d
from zmx_optics3d.app.mesh_child import PARENT_PID_ENV, TOKEN_ENV, go_file, mesh_json, pid_file, process_alive
from zmx_optics3d.app.placement import (
    KIND_MECHANICAL,
    LoadedPart,
    PartFiles,
    PlacementError,
    collision_body,
    load_part,
    optical_step_transform,
    suggest_files,
)
from zmx_optics3d.app.workers import JobCancelled
from zmx_optics3d.geometry.collision import CollisionBody
from zmx_optics3d.geometry.mesh_body import StepBody
from zmx_optics3d.io.import_report import import_zmx
from zmx_optics3d.io.step_reader import StepReadError, coarse_cache_file, lazy_sha256, mesh_cached, read_step, read_step_coarse
from zmx_optics3d.scene.component import Component
from zmx_optics3d.scene.mechanical import absorber_faces

CHILD_MODULE = "zmx_optics3d.app.mesh_child"  # 시험이 대역 모듈로 바꾼다
STAGED, FINE_ONLY = "--staged", "--fine-only"
POLL_S = 0.05
STAGES = 3


@dataclass
class PreparedPart:
    path: Path
    part: LoadedPart | None = None
    collision: CollisionBody | None = None
    error: str | None = None
    lod: str = "fine"
    key: tuple[str, str] | None = None  # 거친 부품: (STEP sha256, 메시 설정 키)
    step: Path | None = None


# ── 메시 자식 장부 ──────────────────────────────────────────────────────────────


def _child_env(token: str) -> dict:
    env = dict(os.environ)
    src = str(Path(zmx_optics3d.__file__).resolve().parents[1])  # 이 패키지를 자식도 import하게(편집 설치·작업 트리 모두)
    env["PYTHONPATH"] = os.pathsep.join([src, *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONIOENCODING"] = "utf-8"
    env[PARENT_PID_ENV] = str(os.getpid())
    env[TOKEN_ENV] = token
    return env


KILL_WAIT_S = 2.0  # 죽인 자식(실행기와 그 아래 실제 인터프리터)을 기다리는 상한
PID_POLL_S = 0.5  # 아직 모르는 실제 pid 파일을 다시 찾아보는 간격
UNLINK_BUDGET_S = 1.0  # 정리 한 번이 파일 지우기 재시도에 쓰는 시간 합계 상한 — 남은 파일은 다음 장부 호출에서 다시 지운다


class RegistryClosed(JobCancelled):
    """`kill_all` 뒤(씬 바꾸기·창 닫기)에 지난 세대의 작업이 자식을 띄우려 했다 — 띄우지 않고 취소로 끝낸다."""


def _try_unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:  # Windows: 막 죽은 자식이 아직 핸들을 쥐고 있다
        return False


@dataclass(eq=False)
class MeshChild:
    key: tuple[str, str]
    step: Path
    cache_dir: Path
    mode: str
    token: str
    process: subprocess.Popen
    stderr_path: Path
    stderr_file: object
    owners: set = field(default_factory=set)
    go: bool = False
    exit_code: int | None = None
    message: str = ""
    real_pid: int | None = None  # 실제 인터프리터 pid(자식이 `<token>.pid`에 적는다 — `process.pid`는 venv 실행기일 수 있다)
    pid_written: float | None = None  # `<token>.pid`를 쓴 시각(epoch 초) — 이 뒤에 생긴 같은 pid는 다른 프로세스
    pid_checked: float = 0.0  # 마지막으로 `<token>.pid`를 찾아본 때(perf_counter) — 폴링마다 읽지 않는다
    killing: bool = False  # `kill`이 죽이는 중 — 다른 폴링이 먼저 정리해도 "죽인 자식"으로 임시 파일까지 지운다

    @property
    def alive(self) -> bool:
        return self.exit_code is None and self.process.poll() is None

    def failure(self) -> str:
        return self.message or f"STEP 삼각화 프로세스 실패(코드 {self.exit_code})"

    def read_real_pid(self) -> int | None:
        """`<token>.pid`를 읽어 한 번 적어 둔다(잠금 밖에서 부른다). 찾은 뒤에는 다시 읽지 않는다."""
        if self.real_pid is None:
            self.pid_checked = time.perf_counter()
            path = pid_file(self.cache_dir, self.token)
            try:
                pid, written = int(path.read_text(encoding="ascii").strip()), path.stat().st_mtime
            except (OSError, ValueError):
                return None
            self.pid_written, self.real_pid = written, pid
        return self.real_pid

    def interpreter_alive(self) -> bool:
        return self.real_pid is not None and process_alive(self.real_pid, None if self.pid_written is None else self.pid_written + 1.0)

    def interpreter_gone(self) -> bool:
        """실행기도, (적힌 pid가 있으면) 실제 인터프리터도 끝났다. 살았는지는 OpenProcess로만 본다(os.kill(pid, 0) 금지)."""
        return self.process.poll() is not None and not self.interpreter_alive()


class MeshChildRegistry:
    """메시 자식 장부 (모듈 설명). 작업 스레드와 메인 스레드가 함께 부르므로 잠근다 — 잠근 채로는 빠른 일만 한다(파일 읽기·
    프로세스 기다리기·파일 지우기 재시도는 잠금 밖)."""

    def __init__(self):
        self._lock = threading.RLock()
        self._children: dict[tuple[str, str], MeshChild] = {}
        self._queue: list[tuple[str, str]] = []  # 정밀 차례를 기다리는 키(띄운 순서)
        self._running: tuple[str, str] | None = None
        self._coarse: dict[tuple[str, str], StepBody] = {}
        self._leftovers: list[Path] = []  # 지우지 못해 다음에 다시 지울 파일
        self.generation = 0  # `kill_all`마다 늘어난다 — 지난 세대의 작업은 자식을 띄우지 못한다
        self.spawned: list[subprocess.Popen] = []
        self.children_spawned: list[MeshChild] = []  # 시험용: 띄운 자식 모두(실제 pid 확인)

    @staticmethod
    def key(step, mesh, cache_dir) -> tuple[str, str]:
        return lazy_sha256(step, cache_dir), mesh.key()

    def child(self, key) -> MeshChild | None:
        with self._lock:
            paths = self._update()
            child = self._children.get(key)
        self._outside(paths)
        return child

    def alive(self, key) -> bool:
        child = self.child(key)
        return child is not None and child.alive

    def start(self, key, step, mesh, cache_dir, owner, mode: str = STAGED, generation: int | None = None) -> MeshChild:
        """키의 살아 있는 자식에 붙거나(소유자만 더한다) 새로 띄운다. `generation`이 지난 세대면 `RegistryClosed`."""
        with self._lock:
            if generation is not None and generation != self.generation:
                raise RegistryClosed("메시 자식 장부가 닫힘(씬을 바꿨거나 창을 닫음)")
            paths = self._update()
            child = self._children.get(key)
            if child is None or not child.alive:
                token = uuid.uuid4().hex
                errors = tempfile.NamedTemporaryFile(prefix="zmx-mesh-", suffix=".err", delete=False)  # 파이프가 차서 자식이 멈추지 않게
                command = [sys.executable, "-m", CHILD_MODULE, mode, str(step), str(cache_dir), mesh_json(mesh)]
                process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors, env=_child_env(token),
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.spawned.append(process)
                child = MeshChild(key, Path(step), Path(cache_dir), mode, token, process, Path(errors.name), errors)
                self.children_spawned.append(child)
                self._children[key] = child
                self._queue.append(key)
            child.owners.add(owner)
            self._pump()
        self._outside(paths)
        return child

    def acquire(self, key, owner) -> None:
        with self._lock:
            child = self._children.get(key)
            if child is not None and child.alive:
                child.owners.add(owner)

    def release(self, owner) -> None:
        """소유자를 놓는다. 아무도 잡지 않은 살아 있는 자식은 죽인다."""
        with self._lock:
            doomed = []
            for key, child in self._children.items():
                if owner in child.owners:
                    child.owners.discard(owner)
                    if not child.owners and child.alive:
                        doomed.append(key)
        for key in doomed:
            self.kill(key)

    def poll(self, key) -> MeshChild | None:
        return self.child(key)

    def fine_state(self, key) -> str | None:
        """"running"(정밀 차례를 받았다), "queued"(차례를 기다린다) 또는 None."""
        with self._lock:
            paths = self._update()
            state = "running" if key == self._running else "queued" if key in self._queue else None
        self._outside(paths)
        return state

    def coarse_body(self, key, step, mesh, cache_dir) -> StepBody:
        """키마다 하나뿐인 거친 몸체. 거친 캐시는 잠금 밖에서 읽고, 먼저 넣은 쪽을 쓴다(두 번 확인)."""
        with self._lock:
            body = self._coarse.get(key)
        if body is None:
            loaded = read_step_coarse(step, mesh, cache_dir)
            with self._lock:
                body = self._coarse.setdefault(key, loaded)
        return body

    def interned(self, key) -> StepBody | None:
        with self._lock:
            return self._coarse.get(key)

    def kill(self, key) -> None:
        """자식을 죽이고(실행기·실제 인터프리터 모두 기다림, 상한 `KILL_WAIT_S`) 파일을 정리한다."""
        with self._lock:
            child = self._children.get(key)
        if child is None:
            return
        child.read_real_pid()  # 죽이기 전에(잠금 밖) — 정리가 진짜 pid로 임시 파일을 찾는다
        with self._lock:
            killed = child.process.poll() is None
            if killed:
                child.killing = True  # 잠금을 놓은 사이 다른 폴링이 정리해도 임시 파일까지 지우게
                child.process.kill()
        if killed:
            end = time.perf_counter() + KILL_WAIT_S
            try:
                child.process.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
            while child.interpreter_alive() and time.perf_counter() < end:
                time.sleep(0.02)
        with self._lock:
            paths = self._finish(child, killed=killed)
            self._pump()
        self._remove(paths)

    def kill_all(self) -> None:
        """모든 자식을 죽인다. 세대를 올려, 이미 돌고 있는 지난 작업이 뒤늦게 자식을 띄우지 못하게 한다."""
        with self._lock:
            self.generation += 1
            keys = list(self._children)
        for key in keys:
            self.kill(key)
        self._remove([])

    def forget(self, key) -> None:
        """키의 거친 몸체와 끝난 자식 기록을 놓는다(그 키의 마지막 거친 항목을 바꾼 뒤)."""
        with self._lock:
            self._coarse.pop(key, None)
            child = self._children.get(key)
            if child is not None and child.exit_code is not None:
                del self._children[key]

    def forget_all(self) -> None:
        """씬을 바꿀 때: 거친 몸체와 끝난 자식 기록을 모두 놓는다(`kill_all` 뒤)."""
        with self._lock:
            self._coarse.clear()
            for key in [k for k, child in self._children.items() if child.exit_code is not None]:
                del self._children[key]

    @property
    def interned_keys(self) -> tuple:
        with self._lock:
            return tuple(self._coarse)

    @property
    def recorded_keys(self) -> tuple:
        with self._lock:
            return tuple(self._children)

    # --- 안쪽 (잠근 채 부른다) ---

    def _update(self) -> list[Path]:
        paths = []
        for child in self._children.values():
            if child.exit_code is None and child.process.poll() is not None:
                paths += self._finish(child, killed=child.killing)
        self._pump()
        return paths

    def _outside(self, paths) -> None:
        """잠금 밖 뒷일: 아직 모르는 실제 pid를 읽고(자식마다 0.5 s에 한 번), 파일을 지운다."""
        now = time.perf_counter()
        with self._lock:
            unknown = [c for c in self._children.values() if c.real_pid is None and c.exit_code is None and now - c.pid_checked >= PID_POLL_S]
        for child in unknown:
            child.read_real_pid()
        self._remove(paths)

    def _finish(self, child: MeshChild, killed: bool) -> list[Path]:
        """끝난(또는 죽인) 자식: 종료 코드·stderr 마지막 줄을 남기고 stderr 파일을 닫는다. 지울 파일 목록을 돌려준다(지우기는
        잠금 밖 `_remove`)."""
        if child.exit_code is not None and child.stderr_file is None:
            return []
        killed = killed or child.killing
        child.exit_code = child.process.returncode if child.process.returncode is not None else -1
        paths = []
        if child.stderr_file is not None:
            try:
                child.stderr_file.seek(0)
                lines = child.stderr_file.read().decode("utf-8", "replace").strip().splitlines()
                child.message = "정밀 메시 취소" if killed else (lines[-1] if lines else "")
            except (OSError, ValueError):
                pass
            child.stderr_file.close()
            child.stderr_file = None
            paths.append(child.stderr_path)
        real = child.real_pid  # 잠금 안에서는 파일을 읽지 않는다 — kill이 먼저 읽어 둔다
        if killed:  # 죽인 자식이 쓰던 임시 파일: 메시 캐시(`<stem>.<pid>-<uuid>.tmp.npz`)와 sha256 색인(`index.json.<pid>-<uuid>.tmp`)
            pid = real if real is not None else child.process.pid
            for pattern in (f"*.{pid}-*.tmp.npz", f"*.{pid}-*.tmp"):
                paths += list(Path(child.cache_dir).glob(pattern))
        paths += [pid_file(child.cache_dir, child.token), go_file(child.cache_dir, child.token)]
        if self._children.get(child.key) is child:  # 그새 같은 키로 새로 띄운 자식의 차례는 건드리지 않는다
            if child.key in self._queue:
                self._queue.remove(child.key)
            if self._running == child.key:
                self._running = None
        return paths

    def _remove(self, paths) -> None:
        """파일을 지운다(잠금 밖). 막 죽은 자식이 핸들을 쥐고 있으면 `UNLINK_BUDGET_S` 안에서 다시 해 보고, 남은 것은 다음 호출로 넘긴다."""
        with self._lock:
            todo, self._leftovers = [*self._leftovers, *paths], []
        end = time.perf_counter() + (UNLINK_BUDGET_S if paths else 0.0)
        while True:
            todo = [path for path in todo if not _try_unlink(path)]
            if not todo or time.perf_counter() >= end:
                break
            time.sleep(0.02)
        if todo:
            with self._lock:
                self._leftovers += todo

    def _pump(self) -> None:
        """정밀 차례: 지금 정밀 단계인 자식이 없으면 기다리는 첫 자식에게 go 파일을 만들어 준다."""
        if self._running is not None:
            running = self._children.get(self._running)
            if running is not None and running.exit_code is None and running.process.poll() is None:
                return
            self._running = None
        while self._queue:
            key = self._queue.pop(0)
            child = self._children.get(key)
            if child is None or child.exit_code is not None or child.process.poll() is not None:
                continue
            try:
                go_file(child.cache_dir, child.token).touch()
            except OSError:
                continue
            child.go = True
            self._running = key
            return


# ── 가져오기 작업 ───────────────────────────────────────────────────────────────


def wait_coarse(context, registry: MeshChildRegistry, key, step, mesh, cache_dir, generation=None) -> StepBody | None:
    """거친 캐시가 생길 때까지 기다린다(자식이 없으면 `--staged`로 띄운다). 그새 전체 캐시가 생겼으면 None(v0.17 길).
    취소면 `JobCancelled`(띄우기 전에도 확인한다) — 자식 소유는 메인 스레드가 결과를 받아 놓는다. 자식 실패는 `StepReadError`."""
    owner = ("import", context.job_id)
    coarse = coarse_cache_file(cache_dir, key[0], mesh)
    if coarse.is_file():
        registry.acquire(key, owner)
    else:
        context.check()
        registry.start(key, step, mesh, cache_dir, owner, STAGED, generation)
        while not coarse.is_file():
            child = registry.poll(key)
            if child is None or not child.alive:
                if coarse.is_file() or mesh_cached(step, mesh, cache_dir):
                    break
                raise StepReadError(child.failure() if child is not None else "STEP 삼각화 프로세스 없음")
            context.check()
            time.sleep(POLL_S)
    if mesh_cached(step, mesh, cache_dir):
        return None
    return registry.coarse_body(key, step, mesh, cache_dir)


def prepare_part(
    context, path, *, index: int = 0, count: int = 1, catalog=None, mesh=None, cache_dir=None, tolerances=None, registry=None,
    generation=None,
) -> PreparedPart:
    """부품 하나를 준비한다. `path`는 경로(짝은 `suggest_files`, PDF 없음) 또는 "부품 가져오기" 창의 `PartFiles`.
    `registry`가 있고 전체 캐시가 없으면 거친 메시 먼저(모듈 설명), 없으면 v0.17처럼 스레드에서 다 읽는다."""
    files = path if isinstance(path, PartFiles) else None
    path = Path(files.zmx or files.step or files.pdf) if files is not None else Path(path)
    base = index * STAGES
    total = count * STAGES
    try:
        chosen = files if files is not None else suggest_files(path)
        zmx, step = chosen.zmx, chosen.step
        step_error, coarse, key = None, None, None
        if step is not None and cache_dir is not None and mesh is not None and registry is not None and not mesh_cached(step, mesh, cache_dir):
            context.progress(base, total, f"{path.name}: STEP 삼각화 (거친 메시 먼저)")
            key = registry.key(step, mesh, cache_dir)
            try:
                coarse = wait_coarse(context, registry, key, step, mesh, cache_dir, generation)
            except StepReadError as error:
                if zmx is None:
                    raise PlacementError(f"STEP을 읽지 못했다: {step.name} ({error})") from error
                step_error = str(error)  # ZMX 렌즈는 STEP 없이 들여온다 — 스레드에서 OCP를 다시 부르지 않는다
        context.check()
        context.progress(base + 1, total, f"{path.name}: 부품 만들기")
        part = load_part(files if files is not None else path, catalog=catalog, mesh=mesh, cache_dir=cache_dir, tolerances=tolerances,
                         step_error=step_error, body=coarse, coarse=coarse is not None)
        context.check()
        context.progress(base + 2, total, f"{path.name}: 간섭 BVH")
        collision = collision_body(part.component)
    except JobCancelled:
        raise
    except Exception as error:  # 한 부품의 뜻밖의 오류(ValueError·KeyError …)가 같이 끌어 놓은 다른 부품을 버리지 않게 (M3 리뷰 L2)
        return PreparedPart(path, error=str(error) or type(error).__name__)
    context.check()
    if coarse is not None:
        return PreparedPart(path, part, collision, lod="coarse", key=key, step=step)
    return PreparedPart(path, part, collision)


def prepare_parts(context, paths, **options) -> list[PreparedPart]:
    """끌어 놓은 경로들을 차례로 준비한다(작업 함수). 한 부품 실패는 그 항목의 `error`로 남긴다."""
    paths = list(paths)
    prepared = []
    for index, path in enumerate(paths):
        context.check()
        prepared.append(prepare_part(context, path, index=index, count=len(paths), **options))
    context.progress(len(paths) * STAGES, len(paths) * STAGES, "가져오기 준비 끝")
    return prepared


# ── 정밀 작업 ──────────────────────────────────────────────────────────────────


class RefineError(RuntimeError):
    """정밀 메시를 만들지 못했다(자식 실패) — 거친 메시를 그대로 둔다."""


@dataclass
class RefinedVariant:
    """한 부품 모양(ZMX 경로, 기구물은 None)의 정밀 결과."""

    transform: np.ndarray | None
    cross_check: object | None
    notes: list[str]
    collision: CollisionBody | None
    absorber: tuple | None  # 기구물의 흡수 face(`attach_body`와 같다)


@dataclass
class RefinedLod:
    """정밀 작업 결과 — LOD 데이터만(부품은 메인 스레드가 지금 씬의 것으로 만든다)."""

    key: tuple[str, str]
    body: StepBody
    variants: dict


def refine_variant(body: StepBody, zmx, name=None, *, catalog=None, tolerances=None) -> RefinedVariant:
    """정밀 몸체 + 부품 모양 → 정렬·교차검증(ZMX+STEP)·흡수 face(기구물)·간섭 BVH. `load_part`와 같은 계산이다."""
    if zmx is None:
        component = Component("refine", faces=(), spec={"kind": KIND_MECHANICAL}, body=body)
        return RefinedVariant(None, None, [], collision_body(component), absorber_faces(body, None))
    report = import_zmx(zmx, catalog)
    transform, cross_check, notes = optical_step_transform(body, report.prescription, tolerances, part=name or report.name)
    component = Component("refine", faces=(), spec={"step_transform": transform.tolist()}, body=body)
    return RefinedVariant(transform, cross_check, notes, collision_body(component), None)


def refine_part(context, registry: MeshChildRegistry, key, step, mesh, cache_dir, variants, *, catalog=None, tolerances=None,
                generation=None) -> RefinedLod:
    """정밀 작업(작업 함수): 키의 자식을 기다리거나(없으면 `--fine-only`를 띄운다) 전체 캐시를 읽고 부품 모양마다 정밀 결과를
    만든다. `variants`는 {ZMX 경로 또는 None: 부품 이름}. 소유자는 `("refine", 작업 번호)` — 메인 스레드가 결과(지난 것 포함)에서
    놓는다. 취소면 `JobCancelled`(띄우기 전에도 확인), 자식 실패면 `RefineError`."""
    owner = ("refine", context.job_id)
    if not mesh_cached(step, mesh, cache_dir):
        if not registry.alive(key):
            context.check()
            registry.start(key, step, mesh, cache_dir, owner, FINE_ONLY, generation)
        while True:
            child = registry.poll(key)
            if child is None or not child.alive:
                break
            context.check()
            time.sleep(POLL_S)
        if not mesh_cached(step, mesh, cache_dir):
            raise RefineError(child.failure() if child is not None else "정밀 메시 프로세스 없음")
    context.check()
    try:
        body = read_step(step, mesh, cache_dir=cache_dir)
    except StepReadError as error:
        raise RefineError(str(error)) from error
    out = {}
    for zmx, name in variants.items():
        context.check()
        out[zmx] = refine_variant(body, zmx, name, catalog=catalog, tolerances=tolerances)
    return RefinedLod(key, body, out)
