"""부품 가져오기 작업 함수와 메시 자식 장부(`app/background_import.py`) — Qt 없이 (v0.7 M3 리뷰 M2·L4, 테스트 공백 4·6;
v0.18 거친 메시 먼저 AC-M2(c)(f)(f2)(h))."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zmx_optics3d.app import background_import
from zmx_optics3d.app.background_import import MeshChildRegistry, prepare_part, wait_coarse
from zmx_optics3d.app.workers import JobCancelled
from zmx_optics3d.geometry.mesh_body import MeshSettings
from zmx_optics3d.io.step_reader import StepReadError, coarse_cache_file, mesh_cached, read_step, read_step_coarse

from test_catalog_index import singlet_zmx, write


class Context:
    """`JobContext` 대역: `cancel_after`번째 취소 확인부터 취소."""

    def __init__(self, cancel_after=None, job_id=1):
        self.job_id = job_id
        self.checks = 0
        self.cancel_after = cancel_after
        self.stages = []

    def cancelled(self):
        self.checks += 1
        return self.cancel_after is not None and self.checks >= self.cancel_after

    def check(self):
        if self.cancelled():
            raise JobCancelled("취소")

    def progress(self, done, total=None, text=""):
        self.stages.append(text)


class BrokenMesh(MeshSettings):
    """자식이 JSON을 풀다 죽는 설정(종료 코드 1, stderr는 traceback) — 정리된 실패(2)가 아닌 자식 충돌. 거친 수준만 있다."""

    def as_dict(self):
        return {"coarse": MeshSettings().as_dict()["coarse"]}


def lens_with_step(root, step_bytes=b"ISO-10303-21;\nthis is not a step file\n"):
    folder = root / "PCX50"
    write(folder / "PCX50.zmx", singlet_zmx(23.0, 0, 4.0, name="PCX50"))
    write(folder / "PCX50.step", step_bytes)
    return folder


def children_gone(registry) -> bool:
    """AC-M2(h): 띄운 자식이 모두 끝났다 — `Popen`(Windows venv에서는 실행기)과, 자식이 적은 실제 인터프리터 pid 둘 다.
    살았는지는 OpenProcess로만 본다(`MeshChild.interpreter_gone`, os.kill(pid, 0) 금지)."""
    return all(child.interpreter_gone() for child in registry.children_spawned) and all(p.poll() is not None for p in registry.spawned)


@pytest.fixture
def registry():
    registry = MeshChildRegistry()
    yield registry
    registry.kill_all()


@pytest.fixture
def child_double(monkeypatch, tmp_path):
    """메시 자식 대역(`tests/mesh_child_double.py`): sentinel 파일이 생길 때까지 정밀 단계를 붙잡고 fine_start·exit를 적는다."""
    monkeypatch.setattr(background_import, "CHILD_MODULE", "mesh_child_double")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(Path(__file__).parent), os.environ.get("PYTHONPATH")])))
    log, sentinel = tmp_path / "double.log", tmp_path / "release"
    monkeypatch.setenv("ZMX_DOUBLE_LOG", str(log))
    monkeypatch.setenv("ZMX_DOUBLE_SENTINEL", str(sentinel))

    def events():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []

    return SimpleNamespace(log=log, sentinel=sentinel, release=sentinel.touch, events=events)


def test_zmx_with_an_unreadable_step_is_imported_as_the_lens_alone(tmp_path, registry):
    """ZMX + 깨진 STEP: 자식 삼각화가 실패해도 렌즈는 들어오고, STEP을 뺀 까닭이 안내 줄에 남는다 (리뷰 M2)."""
    folder = lens_with_step(tmp_path / "lib")
    context = Context()
    prepared = prepare_part(context, folder, mesh=MeshSettings(), cache_dir=tmp_path / "cache", registry=registry)
    assert prepared.error is None, prepared.error
    assert prepared.part.zmx is not None and prepared.part.step is None and prepared.part.component.body is None
    assert any(note.startswith("STEP 외형 PCX50.step: 읽지 못해 생략") for note in prepared.part.notes), prepared.part.notes
    assert any("STEP 삼각화" in text for text in context.stages)  # 자식 프로세스 경로를 탔다


def test_child_that_exits_non_zero_reports_its_last_stderr_line(tmp_path, registry):
    folder = lens_with_step(tmp_path / "lib")
    step, cache = folder / "PCX50.step", tmp_path / "cache"
    with pytest.raises(StepReadError, match="KeyError"):
        wait_coarse(Context(), registry, registry.key(step, BrokenMesh(), cache), step, BrokenMesh(), cache)
    prepared = prepare_part(Context(job_id=2), folder, mesh=BrokenMesh(), cache_dir=cache, registry=registry)  # ZMX가 있으면 렌즈만
    assert prepared.error is None and prepared.part.step is None
    assert any("읽지 못해 생략" in note and "KeyError" in note for note in prepared.part.notes), prepared.part.notes


def test_step_only_part_whose_child_fails_is_rejected(tmp_path, registry):
    step = write(tmp_path / "lib" / "POST1" / "POST1.step", b"not a step")
    prepared = prepare_part(Context(), step.parent, mesh=MeshSettings(), cache_dir=tmp_path / "cache", registry=registry)
    assert prepared.part is None and "STEP을 읽지 못했다" in prepared.error


def test_cancel_kills_the_child_and_removes_its_partial_cache_file(tmp_path, monkeypatch, registry):
    """취소 → 메인 스레드가 가져오기 소유를 놓으면 자식이 실제로 죽었고(returncode 있음), 그 자식이 쓰던 `*.tmp.npz`·stderr 파일도
    지운다 (테스트 공백 6, 리뷰 L4)."""
    cache = tmp_path / "cache"
    cache.mkdir()
    started = []
    real_popen = subprocess.Popen

    def slow_child(command, **kwargs):
        process = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        (cache / f"PCX50.{process.pid}-deadbeef.tmp.npz").write_bytes(b"partial")  # 저장 도중 죽은 것처럼
        (cache / "OTHER.1-cafe.tmp.npz").write_bytes(b"other")  # 다른 프로세스의 임시 파일은 건드리지 않는다
        started.append(process)
        return process

    monkeypatch.setattr(background_import.subprocess, "Popen", slow_child)
    begin = time.perf_counter()
    step = write(tmp_path / "x.step", b"ISO-10303-21;")
    key = registry.key(step, MeshSettings(), cache)
    with pytest.raises(JobCancelled):
        wait_coarse(Context(cancel_after=2), registry, key, step, MeshSettings(), cache)
    [process] = started
    child = registry.child(key)
    assert process.poll() is None  # 소유가 남아 있는 동안은 살아 있다(결과를 받은 메인 스레드가 놓는다)
    registry.release(("import", 1))
    assert process.poll() is not None and process.returncode != 0  # 끝까지 기다린 것이 아니라 죽였다
    assert time.perf_counter() - begin < 10.0
    assert sorted(p.name for p in cache.iterdir() if p.name != "index.json") == ["OTHER.1-cafe.tmp.npz"]
    assert not child.stderr_path.exists() and registry.spawned == [process]


def test_unexpected_error_in_one_part_does_not_drop_the_batch(tmp_path, monkeypatch):
    """한 부품의 뜻밖의 예외(ValueError 등)는 그 부품의 `error`로 남고 나머지는 들어온다. 취소는 그대로 올라간다 (M3 리뷰 L2)."""
    good = tmp_path / "lib" / "PCX50"
    write(good / "PCX50.zmx", singlet_zmx(23.0, 0, 4.0, name="PCX50"))
    bad = tmp_path / "lib" / "BAD1"
    write(bad / "BAD1.zmx", singlet_zmx(23.0, 0, 4.0, name="BAD1"))
    real_load = background_import.load_part

    def flaky_load(path, **options):
        if path.name == "BAD1":
            raise KeyError("missing surface")
        return real_load(path, **options)

    monkeypatch.setattr(background_import, "load_part", flaky_load)
    prepared = background_import.prepare_parts(Context(), [bad, good])
    assert prepared[0].part is None and "missing surface" in prepared[0].error
    assert prepared[1].error is None and prepared[1].part is not None
    with pytest.raises(JobCancelled):
        background_import.prepare_parts(Context(cancel_after=2), [bad, good])


def test_prebuilt_collision_body_is_matched_by_identity_not_by_id():
    """씬에 들어오지 못한 부품의 미리 만든 몸체가, id를 물려받은 다른 부품에 붙지 않는다 (M3 리뷰 L5)."""
    import gc

    from test_app import absorber_part

    from zmx_optics3d.app.placement import PlacementController, collision_body
    from zmx_optics3d.scene.scene import Scene

    scene = Scene()
    placement = PlacementController(scene)
    wrong = collision_body(absorber_part("BIG", [-50, -50, -50], [50, 50, 50], [0, 0, 0]))
    orphan = absorber_part("ORPHAN", [-1, -1, -1], [1, 1, 1], [0, 0, 0])
    placement.provide_body(orphan, wrong)  # scene.add 전에 실패한 가져오기
    stale_id = id(orphan)
    del orphan
    gc.collect()
    kept = []
    for _ in range(200):
        part = absorber_part("NEW", [-1, -1, -1], [1, 1, 1], [0, 0, 0])
        if id(part) == stale_id:
            break
        kept.append(part)
    scene.add("NEW", part)
    assert placement._bodies["NEW"][1] is not wrong
    placement.provide_body(part, wrong)
    placement.discard_body(part)  # 가져오기가 끝나면 남은 항목을 지운다
    placement.provide_body(kept[0] if kept else part, wrong)
    placement.close()
    assert not placement._prebuilt


# ── v0.18 거친 메시 먼저: 단계 나누기·장부 ─────────────────────────────────────────


def _box_with_holes():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    shape = BRepPrimAPI_MakeBox(gp_Pnt(-20, -20, 0), gp_Pnt(20, 20, 10)).Shape()
    for x in (-10.0, 10.0):
        hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 0, -1), gp_Dir(0, 0, 1)), 3.0, 12.0).Shape()
        shape = BRepAlgoAPI_Cut(shape, hole).Shape()
    return shape


def _two_instances_of_one_tshape():
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound

    rod = BRepPrimAPI_MakeCylinder(4.0, 30.0).Shape()
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(20.0, 0.0, 0.0))
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    builder.Add(compound, rod)
    builder.Add(compound, rod.Moved(TopLoc_Location(move)))
    return compound


def _wait_exit(registry, key, timeout=120.0):
    end = time.perf_counter() + timeout
    while registry.alive(key):
        assert time.perf_counter() < end, "메시 자식이 끝나지 않았다"
        time.sleep(0.05)
    return registry.child(key)


@pytest.mark.parametrize("shape", ["box_with_holes", "two_instances"])
def test_staged_child_full_cache_is_array_identical_to_single_pass_read_step(tmp_path, ocp, registry, shape):
    """AC-M2(c): 단계를 나눈 자식의 전체 캐시 = 한 번에 부른 `read_step`(배열 같음). 같은 TShape 두 인스턴스는 쓰고 읽은 뒤에도
    공유(IsPartner)가 남아 있음을 먼저 확인한다(공유 몸체의 Clean·삼각화 순서가 바뀌어도 같은지 보는 경우)."""
    from OCP.TopAbs import TopAbs_SOLID
    from test_mount_seat import write_step

    from zmx_optics3d.io import step_reader

    step = write_step(_box_with_holes() if shape == "box_with_holes" else _two_instances_of_one_tshape(), tmp_path / f"{shape}.step")
    if shape == "two_instances":
        loaded, _ = step_reader._load_shape(step)
        first, second = list(step_reader._iterate(loaded, TopAbs_SOLID))
        assert first.IsPartner(second)
    mesh, cache = MeshSettings(), tmp_path / "cache"
    key = registry.key(step, mesh, cache)
    registry.start(key, step, mesh, cache, "test")
    child = _wait_exit(registry, key)
    assert child.exit_code == 0, child.message
    coarse = read_step_coarse(step, mesh, cache)
    staged, single = read_step(step, mesh, cache_dir=cache), read_step(step, mesh)
    assert staged.mesh_meta["cache"] == "hit" and coarse.lod == "coarse" and staged.lod == "fine"
    assert len(staged.solids) == len(single.solids) == (1 if shape == "box_with_holes" else 2)
    for a, b, c in zip(staged.solids, single.solids, coarse.solids):
        for level in ("mesh_fine", "mesh_coarse"):
            assert np.array_equal(getattr(a, level).vertices, getattr(b, level).vertices)
            assert np.array_equal(getattr(a, level).triangles, getattr(b, level).triangles)
        assert np.array_equal(a.tri_face, b.tri_face) and np.array_equal(a.tri_face_coarse, b.tri_face_coarse)
        assert [(f.kind, f.params, f.area) for f in a.faces] == [(f.kind, f.params, f.area) for f in b.faces]
        assert all(np.array_equal(f.samples, g.samples) for f, g in zip(a.faces, b.faces))
        assert np.array_equal(c.mesh_fine.vertices, b.mesh_coarse.vertices) and np.array_equal(c.tri_face, b.tri_face_coarse)
    assert {k: v for k, v in staged.mesh_meta.items() if k != "cache"} == {k: v for k, v in single.mesh_meta.items() if k != "cache"}


def test_a_second_import_attaches_to_the_live_child_and_shares_one_coarse_body(tmp_path, ocp, registry, child_double):
    """AC-M2(f): 같은 STEP의 두 번째 가져오기는 살아 있는 자식에 붙고(자식 하나), 거친 몸체도 하나다. 첫 가져오기를 놓아도
    두 번째가 잡고 있으면 자식은 산다 — 모두 놓으면 죽고 임시·stderr·go 파일이 남지 않는다 (AC-M2(h))."""
    from test_mount_seat import write_step

    step = write_step(_box_with_holes(), tmp_path / "BOX.step")
    mesh, cache = MeshSettings(), tmp_path / "cache"
    key = registry.key(step, mesh, cache)
    first = wait_coarse(Context(job_id=1), registry, key, step, mesh, cache)
    second = wait_coarse(Context(job_id=2), registry, key, step, mesh, cache)
    assert first is second and first.lod == "coarse" and len(registry.spawned) == 1
    child = registry.child(key)
    assert child.owners == {("import", 1), ("import", 2)} and registry.fine_state(key) == "running"  # 정밀 차례는 받았고 대역이 붙잡는다
    registry.release(("import", 1))
    assert registry.alive(key)
    registry.release(("import", 2))
    assert not registry.alive(key) and children_gone(registry) and child.real_pid is not None  # 실제 인터프리터까지 끝났다
    assert not child.stderr_path.exists()
    leftovers = sorted(p.name for p in cache.iterdir())
    assert not [n for n in leftovers if n.endswith((".tmp.npz", ".go", ".pid"))] and not mesh_cached(step, mesh, cache)
    assert coarse_cache_file(cache, key[0], mesh).is_file()  # 거친 캐시는 남는다


def test_fine_passes_run_one_child_at_a_time(tmp_path, ocp, registry, child_double):
    """AC-M2(f2): 다른 STEP의 두 자식 — 두 번째의 정밀 단계는 첫 자식이 끝난 뒤에야 시작한다(go 파일 차례)."""
    from test_mount_seat import write_step

    mesh, cache = MeshSettings(), tmp_path / "cache"
    steps = [write_step(_box_with_holes(), tmp_path / "A.step"), write_step(_two_instances_of_one_tshape(), tmp_path / "B.step")]
    keys = [registry.key(step, mesh, cache) for step in steps]
    for number, (key, step) in enumerate(zip(keys, steps), start=1):
        assert wait_coarse(Context(job_id=number), registry, key, step, mesh, cache).lod == "coarse"
    a, b = (registry.child(key) for key in keys)
    assert registry.fine_state(keys[0]) == "running" and registry.fine_state(keys[1]) == "queued"
    assert a.go and not b.go and not (cache / f"{b.token}.go").exists()
    child_double.release()  # 대역이 붙잡던 정밀 단계를 놓는다
    for key in keys:
        assert _wait_exit(registry, key).exit_code == 0
    events = [(e["token"], e["event"]) for e in child_double.events()]
    times = {(e["token"], e["event"]): e["t"] for e in child_double.events()}
    assert events.index((b.token, "fine_start")) > events.index((a.token, "exit"))
    assert times[(b.token, "fine_start")] >= times[(a.token, "exit")]
    assert all(mesh_cached(step, mesh, cache) for step in steps)


def test_kill_all_leaves_no_child_or_file_behind(tmp_path, ocp, registry, child_double):
    """AC-M2(h) 장부 쪽: 거친 단계·정밀 대기 중 모두 죽이면 띄운 자식이 모두 끝나 있고 임시·stderr·go·pid 파일이 없다."""
    from test_mount_seat import write_step

    mesh, cache = MeshSettings(), tmp_path / "cache"
    step = write_step(_box_with_holes(), tmp_path / "A.step")
    key = registry.key(step, mesh, cache)
    wait_coarse(Context(), registry, key, step, mesh, cache)
    other = write_step(_two_instances_of_one_tshape(), tmp_path / "B.step")
    registry.start(registry.key(other, mesh, cache), other, mesh, cache, "other")  # 거친 단계 도중일 수 있다
    children = [registry.child(k) for k in (key, registry.key(other, mesh, cache))]
    registry.kill_all()
    assert children_gone(registry) and len(registry.spawned) == 2
    assert not any(c.stderr_path.exists() for c in children)
    assert not [p.name for p in cache.iterdir() if p.name.endswith((".tmp.npz", ".go", ".pid"))]


def test_kill_during_the_full_cache_write_with_a_concurrent_poll_leaves_no_temp_file(tmp_path, ocp, registry, child_double, monkeypatch):
    """재리뷰 N1: 전체 캐시를 쓰는 도중(임시 `*.tmp.npz`·색인 `*.tmp`가 있다) 자식을 죽이는 동안 다른 스레드가 장부를 계속 폴링해도
    — 그 폴링이 먼저 정리하더라도 — 죽인 자식으로 정리해 임시 파일이 남지 않고, 실행기와 실제 인터프리터가 모두 끝난다."""
    import threading

    from test_mount_seat import write_step

    monkeypatch.setenv("ZMX_DOUBLE_HOLD_WRITE", "1")
    mesh, cache = MeshSettings(), tmp_path / "cache"
    step = write_step(_box_with_holes(), tmp_path / "A.step")
    key = registry.key(step, mesh, cache)
    wait_coarse(Context(), registry, key, step, mesh, cache)
    child_double.release()  # 정밀 단계를 하고 전체 캐시 쓰기에서 멈춘다
    end = time.perf_counter() + 120.0
    while not (cache / "in_write").exists():
        assert registry.alive(key) and time.perf_counter() < end, registry.child(key).failure()
        time.sleep(0.05)
    child = registry.child(key)
    deadline = time.perf_counter() + 10.0  # 실제 pid는 장부 폴링이 0.5 s마다 읽는다 — 부하가 크면 아직 못 읽었을 수 있다
    while child.real_pid is None and time.perf_counter() < deadline:
        registry.poll(key)
        time.sleep(0.05)
    assert child.real_pid is not None
    assert list(cache.glob("*.tmp.npz")) and list(cache.glob("index.json.*.tmp"))  # 정말 쓰는 도중이다

    stop = threading.Event()

    def poll():
        while not stop.is_set():
            registry.poll(key)
            registry.fine_state(key)

    poller = threading.Thread(target=poll)
    poller.start()
    try:
        registry.kill(key)
    finally:
        stop.set()
        poller.join(10)
    registry.child(key)  # 남은 파일 재시도
    assert child.exit_code is not None and child.message == "정밀 메시 취소"
    assert children_gone(registry)
    assert not list(cache.glob("*.tmp.npz")) and not list(cache.glob("*.tmp")), sorted(p.name for p in cache.iterdir())
    assert not mesh_cached(step, mesh, cache)
