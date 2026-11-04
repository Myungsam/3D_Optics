"""STEP 읽기 (v0.7 플랜 §3.1, §5 M1 `test_step_reader`).

합성 STEP은 테스트 안에서 OCP로 tmp_path에 쓴다 — 벤더 파일은 쓰지 않는다.
"""

import math
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from zmx_optics3d.geometry.mesh_body import MeshLevel, MeshSettings

pytestmark = pytest.mark.analytic

LENS_R, LENS_H, SPHERE_R, SPHERE_Z = 10.0, 10.0, 50.0, -40.0


def write_step(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert writer.Write(str(path)) == IFSelect_RetDone
    return path


def plano_convex(ocp):
    """원통(r 10, z 0..10) ∩ 구(R 50, 중심 z −40): 평면 + 원통 + 구면."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt

    cylinder = BRepPrimAPI_MakeCylinder(LENS_R, LENS_H).Shape()
    sphere = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, SPHERE_Z), SPHERE_R).Shape()
    return BRepAlgoAPI_Common(cylinder, sphere).Shape()


def lens_volume() -> float:
    edge = SPHERE_Z + math.sqrt(SPHERE_R**2 - LENS_R**2)
    cap = SPHERE_Z + SPHERE_R - edge
    return math.pi * LENS_R**2 * edge + math.pi * cap**2 * (3 * SPHERE_R - cap) / 3


def as_inch_file(path_mm, path_in):
    """mm STEP의 길이 단위 엔터티를 INCH 변환 단위로 바꾼다 — 좌표 수치는 그대로라 크기가 25.4배가 된다."""
    text = path_mm.read_text()
    pattern = r"#(\d+) = \( LENGTH_UNIT\(\) NAMED_UNIT\(\*\) SI_UNIT\(\.MILLI\.,\.METRE\.\) \);"
    match = re.search(pattern, text)
    assert match, "mm 길이 단위 엔터티를 찾지 못했다"
    inch = (
        f"#{match.group(1)} = ( CONVERSION_BASED_UNIT('INCH',#90001) LENGTH_UNIT() NAMED_UNIT(#90002) );\n"
        "#90001 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#90003);\n"
        "#90002 = DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
        "#90003 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );"
    )
    path_in.write_text(text.replace(match.group(0), inch))
    return path_in


@pytest.fixture
def lens_step(ocp, tmp_path):
    return write_step(plano_convex(ocp), tmp_path / "lens.step")


def faces_by_kind(solid, kind):
    return [face for face in solid.faces if face.kind == kind]


def test_plane_sphere_cylinder_lens_face_parameters(lens_step):
    from zmx_optics3d.io.step_reader import read_step

    body = read_step(lens_step, check_walls=False)
    assert len(body.solids) == 1 and body.unit_scale == 1.0
    solid = body.solids[0]
    assert sorted(face.kind for face in solid.faces) == ["cylinder", "plane", "sphere"]
    (plane,), (cylinder,), (sphere,) = (faces_by_kind(solid, k) for k in ("plane", "cylinder", "sphere"))
    assert plane.params["normal"] == pytest.approx((0, 0, -1), abs=1e-12)  # 재료 바깥(−z)
    assert plane.params["origin"][2] == pytest.approx(0.0, abs=1e-9)
    assert plane.area == pytest.approx(math.pi * LENS_R**2, rel=1e-9)
    assert sphere.params["radius"] == pytest.approx(SPHERE_R, rel=1e-9)
    assert sphere.params["center"] == pytest.approx((0, 0, SPHERE_Z), abs=1e-9)
    assert cylinder.params["radius"] == pytest.approx(LENS_R, rel=1e-9)
    assert abs(cylinder.params["axis"][2]) == pytest.approx(1.0, rel=1e-12)
    assert cylinder.params["sense"] == 1.0  # 외경
    assert cylinder.params["t_range"][1] - cylinder.params["t_range"][0] == pytest.approx(
        SPHERE_Z + math.sqrt(SPHERE_R**2 - LENS_R**2), rel=1e-9
    )
    # 표본점은 면 위에 있다
    assert np.hypot(cylinder.samples[:, 0], cylinder.samples[:, 1]) == pytest.approx(LENS_R, rel=1e-9)
    assert np.linalg.norm(sphere.samples - (0, 0, SPHERE_Z), axis=1) == pytest.approx(SPHERE_R, rel=1e-9)


def test_meshes_are_watertight_outward_and_match_volume(lens_step):
    from zmx_optics3d.io.step_reader import read_step

    solid = read_step(lens_step, check_walls=False).solids[0]
    for mesh, rel in ((solid.mesh_fine, 1e-3), (solid.mesh_coarse, 0.05)):
        assert mesh.is_watertight()
        assert mesh.signed_volume() == pytest.approx(lens_volume(), rel=rel)  # 양수 = 바깥 감김
    assert len(solid.mesh_fine.triangles) > len(solid.mesh_coarse.triangles)


def test_tri_face_maps_triangles_to_their_brep_face(lens_step):
    from zmx_optics3d.io.step_reader import read_step

    solid = read_step(lens_step, check_walls=False).solids[0]
    mesh = solid.mesh_fine
    centres = mesh.vertices[mesh.triangles].mean(axis=1)
    kinds = np.array([solid.faces[i].kind for i in solid.tri_face])
    # 현(chord)은 곡면 안쪽으로 최대 δ_lin(0.002 mm)
    assert np.hypot(centres[kinds == "cylinder", 0], centres[kinds == "cylinder", 1]) == pytest.approx(LENS_R, abs=3e-3)
    assert np.abs(centres[kinds == "plane", 2]).max() < 1e-12
    assert np.linalg.norm(centres[kinds == "sphere"] - (0, 0, SPHERE_Z), axis=1) == pytest.approx(SPHERE_R, abs=3e-3)
    assert solid.face_of_triangle(int(np.flatnonzero(kinds == "sphere")[0])).kind == "sphere"
    assert len(solid.tri_face_coarse) == len(solid.mesh_coarse.triangles)


def test_bspline_faces_are_classified(ocp, tmp_path):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    from zmx_optics3d.io.step_reader import read_step

    path = write_step(BRepBuilderAPI_NurbsConvert(plano_convex(ocp), True).Shape(), tmp_path / "nurbs.step")
    solid = read_step(path, check_walls=False).solids[0]
    assert {face.kind for face in solid.faces} == {"bspline"}
    assert all(face.params == {} for face in solid.faces)
    assert solid.mesh_fine.is_watertight()
    assert solid.mesh_fine.signed_volume() == pytest.approx(lens_volume(), rel=1e-3)


def test_inch_file_is_scaled_by_25_4(lens_step, tmp_path):
    from zmx_optics3d.io.step_reader import import_problems, read_step

    mm = read_step(lens_step, check_walls=False)
    inch = read_step(as_inch_file(lens_step, tmp_path / "lens_in.stp"), check_walls=False)
    assert inch.unit_scale == 25.4 and inch.mesh_meta["unit_names"] == ["INCH"]
    low_mm, high_mm = mm.bounds()
    low_in, high_in = inch.bounds()
    np.testing.assert_allclose(high_in - low_in, 25.4 * (high_mm - low_mm), rtol=1e-9)
    sphere = faces_by_kind(inch.solids[0], "sphere")[0]
    assert sphere.params["radius"] == pytest.approx(25.4 * SPHERE_R, rel=1e-9)
    assert any("INCH" in p.message and p.severity == "info" for p in import_problems(inch))


def test_budget_overflow_escalates_linear_and_angular_deflection(ocp, tmp_path):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    from zmx_optics3d.io.step_reader import import_problems, read_step

    path = write_step(BRepPrimAPI_MakeSphere(20.0).Shape(), tmp_path / "ball.step")
    settings = MeshSettings(fine=MeshLevel(0.002, 0.05, 3000), coarse=MeshLevel(0.2, 0.5, 20_000))
    body = read_step(path, settings, check_walls=False)
    fine = body.mesh_meta["solids"][0]["fine"]
    assert fine["step"] >= 1
    # OCC 삼각형 수(예산 판정 기준). 구의 극점 퇴화 삼각형은 병합 뒤 빠진다
    assert len(body.solids[0].mesh_fine.triangles) <= fine["triangles"] <= 3000
    assert fine["linear_deflection_mm"] == pytest.approx(0.002 * 4 ** fine["step"])
    assert fine["angular_deflection_rad"] == pytest.approx(min(0.05 * 2 ** fine["step"], 0.5))
    assert body.fine_linear_deflection_mm() == fine["linear_deflection_mm"]
    assert body.mesh_meta["solids"][0]["coarse"]["step"] == 0
    assert any("예산" in p.message for p in import_problems(body))
    # 예산 안이면 설정 그대로
    loose = read_step(path, check_walls=False).mesh_meta["solids"][0]["fine"]
    assert (loose["step"], loose["linear_deflection_mm"], loose["angular_deflection_rad"]) == (0, 0.002, 0.05)


def test_mesh_cache_hit_and_lazy_rehash(lens_step, tmp_path, monkeypatch):
    from zmx_optics3d.io import step_reader

    calls = []
    original = step_reader._sha256_file
    monkeypatch.setattr(step_reader, "_sha256_file", lambda p: calls.append(p) or original(p))
    cache = tmp_path / "mesh_cache"
    first = step_reader.read_step(lens_step, cache_dir=cache)
    assert first.mesh_meta["cache"] == "miss" and len(calls) == 1
    assert (cache / f"{first.sha256}-{MeshSettings().key()}.npz").is_file()

    second = step_reader.read_step(lens_step, cache_dir=cache)
    assert second.mesh_meta["cache"] == "hit" and len(calls) == 1  # (경로, mtime, size) 같음 → 해시 생략
    assert second.sha256 == first.sha256
    for a, b in zip(first.solids, second.solids):
        np.testing.assert_array_equal(a.mesh_fine.vertices, b.mesh_fine.vertices)
        np.testing.assert_array_equal(a.mesh_fine.triangles, b.mesh_fine.triangles)
        np.testing.assert_array_equal(a.tri_face, b.tri_face)
        assert [f.params for f in a.faces] == [f.params for f in b.faces]
        for fa, fb in zip(a.faces, b.faces):
            np.testing.assert_array_equal(fa.samples, fb.samples)
    assert {k: v for k, v in first.mesh_meta.items() if k != "cache"} == {
        k: v for k, v in second.mesh_meta.items() if k != "cache"
    }

    stat = lens_step.stat()
    os.utime(lens_step, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # mtime만 바뀜 → 재해시, 내용 같아 적중
    third = step_reader.read_step(lens_step, cache_dir=cache)
    assert len(calls) == 2 and third.mesh_meta["cache"] == "hit"

    with open(lens_step, "a", encoding="ascii") as fh:  # 크기·내용이 바뀜 → 재해시, 새 sha
        fh.write("\n")
    fourth = step_reader.read_step(lens_step, cache_dir=cache)
    assert len(calls) == 3 and fourth.sha256 != first.sha256 and fourth.mesh_meta["cache"] == "miss"


def test_other_mesh_settings_use_their_own_cache_entry(lens_step, tmp_path):
    from zmx_optics3d.io.step_reader import read_step

    cache = tmp_path / "mesh_cache"
    read_step(lens_step, cache_dir=cache, check_walls=False)
    coarser = MeshSettings(fine=MeshLevel(0.01, 0.1, 300_000))
    assert coarser.key() != MeshSettings().key()
    assert read_step(lens_step, coarser, cache_dir=cache, check_walls=False).mesh_meta["cache"] == "miss"
    assert len(list(cache.glob("*.npz"))) == 2


def test_corrupt_cache_file_is_treated_as_a_miss_and_rewritten(lens_step, tmp_path):
    """M1: 잘린/손상된 .npz는 미스로 처리 — 경고를 내고 지운 뒤 다시 삼각화해 캐시를 되살린다."""
    from zmx_optics3d.io import step_reader
    from zmx_optics3d.io.step_reader import StepCacheWarning, read_step

    cache = tmp_path / "mesh_cache"
    first = read_step(lens_step, cache_dir=cache, check_walls=False)
    target = cache / f"{first.sha256}-{MeshSettings().key()}.npz"
    assert target.is_file()
    target.write_bytes(b"not a zip file at all")  # BadZipFile을 흉내낸다

    with pytest.warns(StepCacheWarning):
        second = read_step(lens_step, cache_dir=cache, check_walls=False)
    assert second.mesh_meta["cache"] == "miss"
    np.testing.assert_array_equal(second.solids[0].mesh_fine.vertices, first.solids[0].mesh_fine.vertices)

    third = read_step(lens_step, cache_dir=cache, check_walls=False)  # 다시 쓴 캐시는 이제 유효하다
    assert third.mesh_meta["cache"] == "hit"

    target.write_bytes(b"")  # 빈 파일(EOFError)도 같이 다룬다
    with pytest.warns(step_reader.StepCacheWarning):
        assert read_step(lens_step, cache_dir=cache, check_walls=False).mesh_meta["cache"] == "miss"


def test_cache_write_permission_error_does_not_fail_the_import(lens_step, tmp_path, monkeypatch):
    """M1: os.replace가 캐시 쓰기에서 실패해도(Windows 파일 잠금) 가져오기는 정상 결과를 돌려준다."""
    from zmx_optics3d.io import step_reader

    cache = tmp_path / "mesh_cache"
    original_replace = os.replace

    def boom(src, dst):
        if str(dst).endswith(".npz"):
            raise PermissionError("locked")
        return original_replace(src, dst)

    monkeypatch.setattr(step_reader.os, "replace", boom)
    with pytest.warns(step_reader.StepCacheWarning):
        body = step_reader.read_step(lens_step, cache_dir=cache, check_walls=False)
    assert len(body.solids) == 1 and body.mesh_meta["cache"] == "miss"
    assert not list(cache.glob("*.npz"))  # 부분/임시 파일이 남지 않는다


def test_sha256_index_write_failure_is_ignored_but_hash_still_returned(lens_step, tmp_path, monkeypatch):
    """M1: 색인(index.json) 쓰기가 실패해도 lazy_sha256은 계산한 해시를 그대로 돌려준다."""
    from zmx_optics3d.io import step_reader

    cache = tmp_path / "mesh_cache"

    def boom(path, data):
        raise PermissionError("locked")

    monkeypatch.setattr(step_reader, "_write_json_atomic", boom)
    with pytest.warns(step_reader.StepCacheWarning):
        sha = step_reader.lazy_sha256(lens_step, cache)
    assert sha == step_reader._sha256_file(lens_step)


def test_unsupported_and_non_step_files_are_rejected(tmp_path):
    from zmx_optics3d.io.step_reader import StepReadError, UnsupportedCadFormat, is_step_file, read_step, unsupported_reason

    part = tmp_path / "PART.SLDPRT"
    part.write_bytes(b"x")
    with pytest.raises(UnsupportedCadFormat, match="미지원"):
        read_step(part)
    assert unsupported_reason(part) == "CAD 형식 미지원(OCP 불가)"
    assert is_step_file("a.STEP") and is_step_file("b.stp") and not is_step_file(part)
    with pytest.raises(StepReadError):
        read_step(tmp_path / "notes.txt")
    with pytest.raises(StepReadError):
        read_step(tmp_path / "missing.step")


def test_thin_plate_is_reported_as_sliver_info(ocp, tmp_path):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from zmx_optics3d.io.step_reader import SLIVER_MM, import_problems, read_step

    path = write_step(BRepPrimAPI_MakeBox(0.02, 10.0, 10.0).Shape(), tmp_path / "shim.step")
    body = read_step(path)
    assert body.mesh_meta["solids"][0]["min_wall_mm"] == pytest.approx(0.02, rel=1e-6)
    assert body.mesh_meta["slivers"] and all(s["t_mm"] < SLIVER_MM for s in body.mesh_meta["slivers"])
    infos = [p for p in import_problems(body) if "얇은 조각" in p.message]
    assert infos and all(p.severity == "info" for p in infos)
    thick = read_step(write_step(BRepPrimAPI_MakeBox(5.0, 10.0, 10.0).Shape(), tmp_path / "block.step"))
    assert thick.mesh_meta["slivers"] == [] and thick.mesh_meta["solids"][0]["min_wall_mm"] == pytest.approx(5.0)


def test_sliver_info_lines_are_deduplicated_by_face_pair(ocp, tmp_path):
    """LOW: 같은 얇은 벽(면 쌍)의 여러 UV 표본이 리포트에 반복해 나오지 않고 한 줄로 묶인다."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from zmx_optics3d.io.step_reader import import_problems, read_step

    path = write_step(BRepPrimAPI_MakeBox(0.02, 10.0, 10.0).Shape(), tmp_path / "shim2.step")
    body = read_step(path)
    slivers = body.mesh_meta["slivers"]
    assert len(slivers) > 1  # 표본은 여러 개 잡히지만
    walls = {(s["solid"], s["face"], s["hit_face"]) for s in slivers}
    infos = [p for p in import_problems(body) if "얇은 조각" in p.message]
    assert len(infos) == len(walls)  # 리포트 줄은 고유한 면 쌍 수만큼만 — 표본 수만큼 반복되지 않는다


def test_unit_scale_is_never_nan_and_ambiguous_units_warn():
    """LOW: 단위 이름이 없거나·모르거나·섞였을 때 NaN 대신 mm(1.0)으로 보고, 모호하면 WARNING을 낸다."""
    from zmx_optics3d.io.import_report import SEVERITY_WARNING
    from zmx_optics3d.io.step_reader import _unit_ambiguous, _unit_scale, import_problems

    assert _unit_scale([]) == 1.0 and not _unit_ambiguous([])  # 이름 없음 → OCC 기본(mm)
    assert _unit_scale(["MILLIMETRE"]) == 1.0 and not _unit_ambiguous(["MILLIMETRE"])
    assert _unit_scale(["INCH"]) == 25.4 and not _unit_ambiguous(["INCH"])
    assert _unit_scale(["INCH", "FOOT"]) == 1.0 and _unit_ambiguous(["INCH", "FOOT"])  # 섞임 — NaN이 아니다
    assert _unit_scale(["FURLONG"]) == 1.0 and _unit_ambiguous(["FURLONG"])  # 모르는 단위 — NaN이 아니다
    assert not any(math.isnan(_unit_scale(names)) for names in ([], ["INCH"], ["INCH", "FOOT"], ["FURLONG"]))

    body = SimpleNamespace(
        unit_scale=1.0, lod="fine",  # StepBody 흉내(v0.18 lod 필드)
        mesh_meta={"unit_names": ["INCH", "FOOT"], "unit_ambiguous": True, "solids": (), "slivers": ()},
    )
    problems = import_problems(body)
    assert any(p.severity == SEVERITY_WARNING and "알 수 없거나 섞여" in p.message for p in problems)


def test_compound_gives_one_step_solid_per_solid_and_bore_sense(ocp, tmp_path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopoDS import TopoDS_Compound

    from zmx_optics3d.io.step_reader import read_step

    tube = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(15.0, 5.0).Shape(), BRepPrimAPI_MakeCylinder(12.0, 5.0).Shape()).Shape()
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    builder.Add(compound, tube)
    builder.Add(compound, BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape())
    body = read_step(write_step(compound, tmp_path / "pair.step"), check_walls=False)
    assert len(body.solids) == 2 and len(body.mesh_meta["solids"]) == 2
    senses = {round(f.params["radius"], 6): f.params["sense"] for f in body.solids[0].faces if f.kind == "cylinder"}
    assert senses == {15.0: 1.0, 12.0: -1.0}
    assert all(solid.mesh_fine.is_watertight() for solid in body.solids)


def test_mesh_settings_from_settings_file_values():
    from zmx_optics3d.io.settings import default_settings
    from zmx_optics3d.io.step_reader import mesh_settings_from

    assert mesh_settings_from(default_settings().mesh) == MeshSettings()
    custom = SimpleNamespace(fine=MeshLevel(0.01, 0.1, 5), coarse=MeshLevel(1.0, 0.5, 6))
    assert mesh_settings_from(custom) == MeshSettings(MeshLevel(0.01, 0.1, 5), MeshLevel(1.0, 0.5, 6))
