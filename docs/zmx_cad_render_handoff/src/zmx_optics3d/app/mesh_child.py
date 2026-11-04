"""STEP 삼각화 자식 프로세스: 메시 캐시만 채우고 끝난다 (v0.7 M3, v0.18 거친 메시 먼저 — `app/background_import.py`).

OCP(cadquery-ocp) 호출은 GIL을 쥔 채 수 초씩 돌아(실측: 54 MB STEP에서 GIL 6.6 s 독점) 작업 스레드로 옮겨도
UI가 멈춘다. 그래서 캐시에 없는 첫 삼각화는 이 프로세스가 하고, 부모는 캐시 적중으로 읽는다. 취소는 프로세스 종료다.

    python -m zmx_optics3d.app.mesh_child --staged|--fine-only <step> <cache_dir> <mesh_json>

- `--staged`: STEP을 한 번 읽어 거친 단계 → **거친 캐시**를 쓰고, 우선순위를 낮춘 뒤(다음 가져오기의 거친 자식이 CPU를
  먼저 쓰게) `<cache_dir>/<token>.go` 파일이 생길 때까지 100 ms마다 기다린다(정밀 자식은 한 번에 하나 — 부모의
  `MeshChildRegistry`가 차례로 만든다). 그다음 정밀 단계 + 얇은 벽 → 전체 캐시
- `<token>`은 부모가 준 환경변수 `ZMX_MESH_TOKEN`(없으면 pid)이다. 시작하면 `<cache_dir>/<token>.pid`에 자기 pid를 적는다 —
  Windows venv의 python.exe는 실제 인터프리터를 자식으로 띄워 `Popen.pid`가 이 프로세스의 pid가 아니므로, 부모는 이 파일로
  죽인 자식의 임시 캐시(`*.<pid>-*.tmp.npz`)를 찾는다
- `--fine-only`: 거친 캐시가 이미 있고 전체 캐시만 없을 때(정밀 메시 취소 뒤 다시 가져오기·"정밀 메시 다시 만들기"). 같은
  길이고 거친 캐시는 없을 때만 쓴다
- 기다리는 동안 부모 프로세스(환경변수 `ZMX_MESH_PARENT_PID`, 없으면 직계 부모)가 사라지면 정밀 단계 없이 끝난다(고아로
  남지 않게 — 위 이유로 직계 부모는 앱이 아닐 수 있다)

종료 코드: 0 성공, 2 STEP 읽기 실패(사유는 stderr 한 줄), 3 인자 오류, 4 부모가 사라짐.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from zmx_optics3d.geometry.mesh_body import MeshLevel, MeshSettings
from zmx_optics3d.io.step_reader import StepReadError, read_step_staged

MODES = ("--staged", "--fine-only")
GO_POLL_S = 0.1
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
SYNCHRONIZE = 0x00100000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
FILETIME_EPOCH = 116444736000000000  # 1601 → 1970, 100 ns 단위
PARENT_PID_ENV = "ZMX_MESH_PARENT_PID"
TOKEN_ENV = "ZMX_MESH_TOKEN"


class ParentGone(Exception):
    """go 파일을 기다리는 동안 부모가 끝났다."""


def mesh_from_json(text: str) -> MeshSettings:
    data = json.loads(text)
    return MeshSettings(MeshLevel(**data["fine"]), MeshLevel(**data["coarse"]))


def mesh_json(mesh: MeshSettings) -> str:
    return json.dumps(mesh.as_dict())


def go_file(cache_dir, token: str) -> Path:
    return Path(cache_dir) / f"{token}.go"


def pid_file(cache_dir, token: str) -> Path:
    return Path(cache_dir) / f"{token}.pid"


_KERNEL32 = None


def _kernel32():
    """kernel32 함수에 argtypes·restype을 정한 이 모듈 전용 핸들(64비트 HANDLE이 int로 잘리지 않게). 전역 `ctypes.windll`은
    건드리지 않는다."""
    global _KERNEL32
    if _KERNEL32 is None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        prototypes = {
            "GetCurrentProcess": ([], wintypes.HANDLE),
            "SetPriorityClass": ([wintypes.HANDLE, wintypes.DWORD], wintypes.BOOL),
            "OpenProcess": ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            "WaitForSingleObject": ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            "GetProcessTimes": ([wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (argtypes, restype) in prototypes.items():
            function = getattr(kernel32, name)
            function.argtypes, function.restype = argtypes, restype
        _KERNEL32 = kernel32
    return _KERNEL32


def lower_priority() -> None:
    try:
        if sys.platform == "win32":
            kernel32 = _kernel32()
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(5)
    except (OSError, AttributeError):
        pass  # 우선순위는 최적화일 뿐이다


def process_alive(pid: int, created_before: float | None = None) -> bool:
    """pid 프로세스가 아직 도는가. Windows는 OpenProcess + WaitForSingleObject(0)로만 본다 — `os.kill(pid, 0)`은 Windows에서
    프로세스를 끝내 버린다. `created_before`(epoch 초)를 주면 그 뒤에 만들어진 프로세스는 pid를 다시 쓴 다른 프로세스로 보고
    끝난 것으로 친다(GetProcessTimes). 그 밖의 OS는 /proc을 본다."""
    if sys.platform != "win32":
        return Path(f"/proc/{pid}").exists()
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        if kernel32.WaitForSingleObject(handle, 0) == 0:  # WAIT_OBJECT_0 = 끝남
            return False
        if created_before is not None:
            times = [wintypes.FILETIME() for _ in range(4)]
            if kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
                if (ticks - FILETIME_EPOCH) / 1e7 > created_before:
                    return False  # pid를 물려받은 다른 프로세스
        return True
    finally:
        kernel32.CloseHandle(handle)


def _parent_alive(ppid: int) -> bool:
    if sys.platform != "win32":
        return os.getppid() == ppid
    return process_alive(ppid)


def wait_for_go(cache_dir, token: str, ppid: int) -> None:
    """우선순위를 낮추고 `<token>.go`를 기다린다. 부모가 사라지면 `ParentGone`."""
    lower_priority()
    target = go_file(cache_dir, token)
    while not target.exists():
        if not _parent_alive(ppid):
            raise ParentGone
        time.sleep(GO_POLL_S)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4 or argv[0] not in MODES:
        print("사용법: mesh_child --staged|--fine-only <step> <cache_dir> <mesh_json>", file=sys.stderr)
        return 3
    _, path, cache_dir, mesh_json = argv
    ppid = int(os.environ.get(PARENT_PID_ENV) or os.getppid())
    token = os.environ.get(TOKEN_ENV) or str(os.getpid())
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        pid_file(cache_dir, token).write_text(str(os.getpid()), encoding="ascii")
        read_step_staged(path, mesh_from_json(mesh_json), cache_dir, between=lambda: wait_for_go(cache_dir, token, ppid))
    except ParentGone:
        return 4
    except (StepReadError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
