"""메시 자식 대역 (v0.18 시험, `background_import.CHILD_MODULE`을 이 모듈로 바꾼다 — tests 폴더가 PYTHONPATH에 있어야 한다).

진짜 `app/mesh_child.py`를 그대로 돌리되(거친 캐시 → go 파일 대기 → 정밀 단계), go 파일 뒤 정밀 단계 전에
- 환경변수 `ZMX_DOUBLE_SENTINEL`(경로)이 있으면 그 파일이 생길 때까지 더 기다리고
- 환경변수 `ZMX_DOUBLE_LOG`(경로)가 있으면 `{"event": "fine_start"|"exit", "token", "t"}` 줄을 덧붙이고
- 환경변수 `ZMX_DOUBLE_FAIL`이 있으면 정밀 단계 대신 실패한다(종료 코드 2, stderr 한 줄).
- 환경변수 `ZMX_DOUBLE_HOLD_WRITE`가 있으면 정밀 단계를 다 하고 **전체 캐시를 쓰는 도중**에 멈춘다: 진짜 이름 규칙의 임시 파일
  (`<stem>.<pid>-<uuid>.tmp.npz`)과 색인 임시 파일(`index.json.<pid>-<uuid>.tmp`)을 남기고 `<cache_dir>/in_write`를 만든 뒤 기다린다
  (죽일 때 정리를 보는 시험용).
"""

import json
import os
import sys
import time
from pathlib import Path

from zmx_optics3d.app import mesh_child
from zmx_optics3d.io import step_reader
from zmx_optics3d.io.step_reader import StepReadError

FAIL_MESSAGE = "합성 정밀 단계 실패"


def log(event: str) -> None:
    target = os.environ.get("ZMX_DOUBLE_LOG")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, "token": os.environ.get(mesh_child.TOKEN_ENV), "t": time.time()}) + "\n")


def main(argv=None) -> int:
    real_wait = mesh_child.wait_for_go

    def wait(cache_dir, token, ppid):
        real_wait(cache_dir, token, ppid)
        sentinel = os.environ.get("ZMX_DOUBLE_SENTINEL")
        while sentinel and not Path(sentinel).exists():
            if not mesh_child._parent_alive(ppid):
                raise mesh_child.ParentGone
            time.sleep(0.05)
        log("fine_start")
        if os.environ.get("ZMX_DOUBLE_FAIL"):
            raise StepReadError(FAIL_MESSAGE)

    mesh_child.wait_for_go = wait
    if os.environ.get("ZMX_DOUBLE_HOLD_WRITE"):
        real_write = step_reader._write_npz
        ppid = int(os.environ.get(mesh_child.PARENT_PID_ENV) or os.getppid())

        def held_write(target, arrays, *, compressed):
            if not compressed:  # 거친 캐시는 그대로 쓴다
                return real_write(target, arrays, compressed=compressed)
            stem = f"{os.getpid()}-{os.urandom(4).hex()}"
            (target.parent / f"{target.stem}.{stem}.tmp.npz").write_bytes(b"partial")
            (target.parent / f"index.json.{stem}.tmp").write_bytes(b"{")
            (target.parent / "in_write").touch()
            log("in_write")
            while mesh_child._parent_alive(ppid):
                time.sleep(0.05)
            raise mesh_child.ParentGone

        step_reader._write_npz = held_write
    try:
        return mesh_child.main(argv)
    finally:
        log("exit")


if __name__ == "__main__":
    sys.exit(main())
