"""STEP ↔ ZMX 정렬·교차검증 (v0.7 플랜 §3.3, §5 M2 `test_step_align`, AC-4).

합성 접합 렌즈 STEP(32-299 형상, F15)을 테스트 안에서 OCP로 만든다 — 벤더 파일은 쓰지 않는다.
"""

import csv
import io
import math
from dataclasses import replace

import numpy as np
import pytest

import lens_steps as L

pytestmark = pytest.mark.analytic

E = L.EDMUND_32299


def _rx(**overrides):
    args = {"radii": E["radii"], "thicknesses": E["thicknesses"], "glasses": E["glasses"], "semi_diameter": E["diam"], "mema": E["rim"]}
    args.update(overrides)
    return L.prescription(**args)


def _body(tmp_path, name="lens", pose=None, **overrides):
    from zmx_optics3d.io.step_reader import read_step

    shape = L.lens(overrides.get("radii", E["radii"]), overrides.get("thicknesses", E["thicknesses"]), overrides.get("rim", E["rim"]), tilts=overrides.get("tilts"))
    if pose is not None:
        shape = L.posed_by(shape, pose)
    return read_step(L.write_step(shape, tmp_path / f"{name}.step"), check_walls=False)


def _roll_is_step_x_projection(transform: np.ndarray) -> None:
    z = transform[2, :3]
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = helper - (helper @ z) * z
    assert transform[0, :3] == pytest.approx(x / np.linalg.norm(x), abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_pose_is_recovered_to_1e_9(ocp, tmp_path, seed):
    """부품 로컬에서 만든 렌즈를 임의 자세 T로 옮겨 STEP에 쓰면, 정렬 M은 M·T = Rz(φ)(병진 0)를 1e-9로 복원한다."""
    from zmx_optics3d.scene.step_align import STATUS_OK, align_and_compare

    pose = L.random_pose(seed)
    result = align_and_compare(_rx(), _body(tmp_path, pose=pose, name=f"posed{seed}"))
    assert result.status == STATUS_OK, result.warnings()
    roundtrip = result.transform @ pose
    assert roundtrip[:3, 3] == pytest.approx(np.zeros(3), abs=1e-9)
    assert roundtrip[:3, 2] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9) and roundtrip[2, :3] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert roundtrip[3] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    _roll_is_step_x_projection(result.transform)  # 축 둘레 회전은 결정적(STEP x축 투영)
    for delta in result.deltas:
        assert abs(delta.delta) <= 1e-9, delta.message()


def test_reversed_step_is_matched_to_zmx_surface_order(ocp, tmp_path):
    """STEP이 광축 반대로 놓여도 ZMX 곡률 열에 맞는 방향을 골라 첫 ZMX 면 정점이 원점, 광축이 +z다."""
    from zmx_optics3d.scene.step_align import STATUS_OK, align_and_compare

    flip = np.diag([1.0, -1.0, -1.0, 1.0])  # x축 둘레 180°: 원래 +z 광축이 STEP −z
    flip[:3, 3] = (5.0, -2.0, 30.0)
    result = align_and_compare(_rx(), _body(tmp_path, pose=flip))
    assert result.status == STATUS_OK, result.warnings()
    assert result.alignment.axis_direction == pytest.approx([0.0, 0.0, -1.0], abs=1e-12)  # 광축 = STEP −z
    assert (result.transform @ flip)[:3, 3] == pytest.approx(np.zeros(3), abs=1e-9)
    assert [s.radius for s in result.alignment.surfaces] == pytest.approx(list(E["radii"]), abs=1e-9)


def test_cemented_interface_duplicated_in_both_bodies_is_one_surface(ocp, tmp_path):
    """F14/F15: 접합면 구는 두 몸체에 하나씩 있다 → 1e-6 mm 안에서 한 면으로 합치고 두 몸체를 모두 기록한다."""
    from zmx_optics3d.scene.step_align import align_step, element_count

    body = _body(tmp_path)
    assert len(body.solids) == 2 and sum(face.kind == "sphere" for s in body.solids for face in s.faces) == 4
    alignment = align_step(body)
    assert [set(s.solids) for s in alignment.surfaces] == [{0}, {0, 1}, {1}]
    assert element_count(alignment) == 2
    assert alignment.rim_radius == pytest.approx(E["rim"], abs=1e-12)



def test_cemented_interface_duplicated_with_export_noise_still_merges(ocp, tmp_path):
    """두 몸체의 접합면 구가 1e-5 mm 어긋나도(CAD 내보내기 잡음) 부품 크기 비례 허용오차로 한 면이 된다.

    옛 절대 허용오차 1e-6 mm는 면을 넷으로 세어 `fail_to_align`이었다. 이제 1e-6 + 1e-5·max(L, |R|)이고
    L(표본 경계 상자 대각선) ≈ 8 mm라 ≈ 8e-5 mm다.
    """
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    from zmx_optics3d.io.step_reader import read_step
    from zmx_optics3d.scene.step_align import STATUS_OK, align_and_compare

    (r1, r2, r3), (t1, t2) = E["radii"], E["thicknesses"]
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    builder.Add(compound, L.element(0.0, r1, t1, r2, E["rim"]))
    builder.Add(compound, L.element(t1 + 1e-5, r2, t1 + t2, r3, E["rim"]))  # 둘째 몸체의 접합면만 1e-5 mm 뒤
    body = read_step(L.write_step(compound, tmp_path / "noisy.step"), check_walls=False)
    result = align_and_compare(_rx(), body)
    assert result.status == STATUS_OK, (result.status, result.message, result.warnings())
    assert [set(s.solids) for s in result.alignment.surfaces][1] == {0, 1}


@pytest.mark.parametrize(
    "overrides,item",
    [
        ({"radii": (8.63, -5.29, -51.5)}, "R3(S3)"),  # |ΔR| 0.33 > 0.05117
        ({"thicknesses": (3.0, 0.9)}, "T2(S2)"),  # |ΔCT| 0.1 > 0.05
        ({"rim": 3.2}, "diameter"),  # Ø 6.4 vs MEMA 6.25
        ({"tilts": (0.0, 0.0, 2e-3)}, "axis_tilt"),  # 뒷면만 2 mrad 기울임
    ],
    ids=["radius", "thickness", "diameter", "tilt"],
)
def test_perturbed_step_warns_only_on_the_perturbed_item(ocp, tmp_path, overrides, item):
    from zmx_optics3d.io.import_report import SEVERITY_WARNING, cross_check_problems
    from zmx_optics3d.scene.step_align import STATUS_WARN, align_and_compare

    result = align_and_compare(_rx(), _body(tmp_path, **overrides))
    assert result.status == STATUS_WARN
    assert [delta.item for delta in result.failed] == [item]
    problems = cross_check_problems(result)
    warnings = [p.message for p in problems if p.severity == SEVERITY_WARNING]
    assert len(warnings) == 1 and item in warnings[0]


def test_tolerance_arguments_flip_the_verdict(ocp, tmp_path):
    """허용오차는 인자다: 같은 몸체가 기본 허용오차에서는 ok, 좁히면 warn, 넓히면 다시 ok."""
    from zmx_optics3d.scene.step_align import STATUS_OK, STATUS_WARN, CrossCheckTolerances, align_and_compare

    body = _body(tmp_path, radii=(8.63, -5.29, -51.2))  # ΔR3 0.03 mm, 기본 허용 max(0.1 % · 51.17, 0.01) = 0.0512
    assert align_and_compare(_rx(), body).status == STATUS_OK
    tight = CrossCheckTolerances(radius_rel=1e-4)
    result = align_and_compare(_rx(), body, tight)
    assert result.status == STATUS_WARN and [d.item for d in result.failed] == ["R3(S3)"]
    assert result.tolerances is tight

    thick = _body(tmp_path, name="thick", thicknesses=(3.0, 0.9))
    assert align_and_compare(_rx(), thick).status == STATUS_WARN
    assert align_and_compare(_rx(), thick, CrossCheckTolerances(center_thickness_mm=0.2)).status == STATUS_OK


def test_diameter_falls_back_to_diam_without_mema(ocp, tmp_path):
    """MEMA가 없으면 지름을 DIAM(2 × 2.8125)과 비교하고 "DIAM 대체"를 표시한다 — Edmund형은 그래서 경고가 난다."""
    from zmx_optics3d.io.import_report import SEVERITY_INFO, cross_check_problems
    from zmx_optics3d.scene.step_align import DIAMETER_DIAM, DIAMETER_MEMA, STATUS_WARN, align_and_compare

    body = _body(tmp_path)
    assert align_and_compare(_rx(), body).diameter_source == DIAMETER_MEMA
    result = align_and_compare(_rx(mema=None), body)
    assert result.diameter_source == DIAMETER_DIAM and "DIAM 대체" in result.message
    assert result.status == STATUS_WARN and [d.item for d in result.failed] == ["diameter"]
    diameter = result.failed[0]
    assert (diameter.step, diameter.zmx) == (pytest.approx(6.25), pytest.approx(5.625))
    assert any(p.severity == SEVERITY_INFO and "DIAM 대체" in p.message for p in cross_check_problems(result))


def test_mismatched_surface_count_or_missing_rim_fails_to_align(ocp, tmp_path):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    from zmx_optics3d.io.import_report import SEVERITY_WARNING, cross_check_problems
    from zmx_optics3d.io.step_reader import read_step
    from zmx_optics3d.scene.step_align import STATUS_FAIL, align_and_compare

    singlet = L.prescription((8.63, -51.17), (3.0,), ("N-BAF10",), 2.8125, 3.125)
    result = align_and_compare(singlet, _body(tmp_path))
    assert result.status == STATUS_FAIL and result.transform is None and "광학면 수" in result.message
    assert [p.severity for p in cross_check_problems(result)] == [SEVERITY_WARNING]

    nurbs = L.write_step(BRepBuilderAPI_NurbsConvert(L.lens(E["radii"], E["thicknesses"], E["rim"]), True).Shape(), tmp_path / "nurbs.step")
    result = align_and_compare(_rx(), read_step(nurbs, check_walls=False))
    assert result.status == STATUS_FAIL and "림" in result.message


def test_flat_annular_bevel_is_not_an_optical_surface(ocp, tmp_path):
    """평오목 렌즈 가장자리의 평탄환(축을 덮지 않는 평면)은 광학면이 아니다. 평면 광학면은 R = inf로 맞는다."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    from zmx_optics3d.io.step_reader import read_step
    from zmx_optics3d.scene.step_align import STATUS_OK, align_and_compare

    core = L.element(0.0, -20.0, 2.0, math.inf, 4.0)  # 오목(R −20) 앞면 + 평면 뒷면, Ø8
    flange = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -0.5), gp_Dir(0, 0, 1)), 6.0, 2.5).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1.0), gp_Dir(0, 0, 1)), 4.0, 4.0).Shape()
    shape = BRepAlgoAPI_Fuse(core, BRepAlgoAPI_Cut(flange, hole).Shape()).Shape()
    body = read_step(L.write_step(shape, tmp_path / "pcv.step"), check_walls=False)
    rx = L.prescription((-20.0, math.inf), (2.0,), ("N-BK7",), 4.0, 6.0)
    result = align_and_compare(rx, body)
    assert result.status == STATUS_OK, (result.message, result.warnings())
    assert [s.kind for s in result.alignment.surfaces] == ["sphere", "plane"]
    assert result.alignment.rim_radius == pytest.approx(6.0)


def test_settings_fill_the_tolerance_argument(tmp_path):
    """io/settings가 설정 파일의 cross_check·asphere_fit으로 `CrossCheckTolerances`를 채운다(scene은 설정을 모른다)."""
    import json

    from zmx_optics3d.io.settings import cross_check_tolerances, default_settings, load_settings
    from zmx_optics3d.scene.step_align import CrossCheckTolerances

    assert cross_check_tolerances(default_settings()) == CrossCheckTolerances()
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"cross_check": {"axis_tilt_mrad": 0.5}, "asphere_fit": {"max_sag_residual_um": 2.0}}), encoding="utf-8")
    tolerances = cross_check_tolerances(load_settings(path))
    assert tolerances == replace(CrossCheckTolerances(), axis_tilt_mrad=0.5, sag_residual_um=2.0)


def test_cross_check_csv_round_trip_and_catalog_tool(ocp, tmp_path):
    """폴더 두 개(정상·편차)를 일괄 비교해 CSV로 쓰고 다시 읽는다. 정렬 실패 부품도 한 줄로 남는다."""
    from zmx_optics3d.io.cross_check_csv import COLUMNS, read_cross_check_csv
    from zmx_optics3d.tools.cross_check_catalog import find_pairs, main, run_catalog, summary_lines

    root = tmp_path / "lib"
    for part, radii in (("GOOD", E["radii"]), ("BENT", (8.63, -5.29, -51.5))):
        folder = root / part
        folder.mkdir(parents=True)
        (folder / f"{part}.zmx").write_text(L.zmx_text(E["radii"], E["thicknesses"], E["glasses"], E["diam"], E["rim"], name=part), encoding="utf-8")
        L.write_step(L.lens(radii, E["thicknesses"], E["rim"]), folder / f"{part}.stp")
    broken = root / "EMPTY"
    broken.mkdir()
    (broken / "EMPTY.zmx").write_text(L.zmx_text(E["radii"], E["thicknesses"], E["glasses"], E["diam"], E["rim"]), encoding="utf-8")
    (broken / "EMPTY.step").write_text("not a step file", encoding="utf-8")
    assert [p.part for p in find_pairs(root)] == ["BENT", "EMPTY", "GOOD"]

    out = tmp_path / "cc.csv"
    entries = run_catalog(root, out)
    assert {e.result.part: e.result.status for e in entries} == {"BENT": "warn", "EMPTY": "fail_to_align", "GOOD": "ok"}
    rows = read_cross_check_csv(out)
    assert list(rows[0]) == list(COLUMNS)
    assert [r["status"] for r in rows if r["part"] == "EMPTY"] == ["fail_to_align"]
    bent = {r["item"]: r for r in rows if r["part"] == "BENT"}
    assert bent["R3(S3)"]["ok"] == "0" and float(bent["R3(S3)"]["delta"]) == pytest.approx(-0.33, abs=1e-9)
    assert bent["diameter"]["zmx_path"] == "BENT/BENT.zmx"
    assert "쌍 3: ok 1 · warn 1 · fail_to_align 1" == summary_lines(entries)[0]
    first = out.read_bytes()
    run_catalog(root, out)
    assert out.read_bytes() == first  # 같은 입력 → 바이트 동일 CSV

    main([str(root), "--out", str(tmp_path / "cli.csv"), "--settings", str(tmp_path / "missing.json")])
    assert len(read_cross_check_csv(tmp_path / "cli.csv")) == len(rows)


def _part_folder(root, name, zmx_radii, step_radii, pose):
    folder = root / name
    folder.mkdir(parents=True)
    elements = len(zmx_radii) - 1
    text = L.zmx_text(zmx_radii, E["thicknesses"][:elements], E["glasses"][:elements], E["diam"], E["rim"], name=name)
    (folder / f"{name}.zmx").write_text(text, encoding="utf-8")
    shape = L.posed_by(L.lens(step_radii, E["thicknesses"], E["rim"]), pose)
    L.write_step(shape, folder / f"{name}.stp")
    return folder


def test_load_part_uses_the_step_alignment_and_reports_deviations(ocp, tmp_path):
    """app/placement.load_part: STEP 외형 변환 = step_align 정렬(첫 면 정점 = 로컬 원점, 광축 +z), 외경 = MEMA.
    편차는 가져오기 리포트 WARNING이고 부품은 그대로 만들어진다."""
    from zmx_optics3d.app.placement import body_meshes, load_part, step_transform_of
    from zmx_optics3d.io.import_report import SEVERITY_INFO, SEVERITY_WARNING

    pose = L.random_pose(7)
    part = load_part(_part_folder(tmp_path, "GOOD", E["radii"], E["radii"], pose))
    assert part.cross_check.status == "ok"
    assert step_transform_of(part.component) == pytest.approx(part.cross_check.transform, abs=0)
    assert step_transform_of(part.component) @ pose == pytest.approx(
        np.block([[part.cross_check.transform[:3, :3] @ pose[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]), abs=1e-9
    )
    vertices = body_meshes(part.component, fine=True).vertices
    on_axis = vertices[np.hypot(vertices[:, 0], vertices[:, 1]) < 1e-6]
    assert on_axis[:, 2].min() == pytest.approx(0.0, abs=1e-9)  # 첫 면 정점 = 부품 원점(ZMX face와 같은 좌표)
    assert on_axis[:, 2].max() == pytest.approx(sum(E["thicknesses"]), abs=1e-9)
    assert (part.lens_diameter, part.diameter_source) == (pytest.approx(6.25), "MEMA")
    assert any(p.severity == SEVERITY_INFO and "교차검증 통과" in p.message for p in part.report.problems)

    bent = load_part(_part_folder(tmp_path, "BENT", E["radii"], (8.63, -5.29, -51.5), pose))
    assert bent.component is not None and bent.cross_check.status == "warn"
    warnings = [p.message for p in bent.report.problems if p.severity == SEVERITY_WARNING and "STEP↔ZMX" in p.message]
    assert len(warnings) == 1 and "R3(S3)" in warnings[0]  # (나머지 WARNING은 카탈로그 밖 모델유리 대체)


def test_load_part_falls_back_to_step_only_alignment(ocp, tmp_path):
    """ZMX 면 열과 STEP 면 수가 다르면 정렬 실패(WARNING)지만 외형은 STEP 광학면만으로 정렬한다."""
    from zmx_optics3d.app.placement import load_part, step_transform_of
    from zmx_optics3d.io.import_report import SEVERITY_WARNING

    part = load_part(_part_folder(tmp_path, "ODD", (8.63, -51.17), E["radii"], np.eye(4)))
    assert part.cross_check.status == "fail_to_align"
    assert any(p.severity == SEVERITY_WARNING and "정렬 실패" in p.message for p in part.report.problems)
    assert any("STEP 광학면만으로" in note for note in part.notes)
    assert step_transform_of(part.component) == pytest.approx(np.eye(4), abs=1e-12)  # 합성 렌즈는 이미 로컬 좌표


def test_near_concentric_centres_do_not_fake_a_tilt():
    """중심 퍼짐이 σ/TILT_NOISE_RAD(σ = 1e-6·크기 = 중심 잡음) 이하면 중심 직선을 쓰지 않는다 (옛 문턱 1e-6 mm 절대).

    거의 동심인 두 구(중심 0.01 mm 떨어짐)에 1e-6 mm 가로 잡음 → 옛 규칙은 0.1 mrad 가짜 기울기(허용 경계).
    """
    from zmx_optics3d.scene.step_align import _axis_tilt_mrad, _AxisSurface

    def sphere(t, radius, centre):
        return _AxisSurface("sphere", t, radius, 5.0, frozenset({0}), np.zeros((0, 3)), centre=np.asarray(centre, dtype=float))

    axis = np.array([0.0, 0.0, 1.0])
    concentric = [sphere(0.0, 20.0, (0.0, 0.0, 20.0)), sphere(0.01, 20.0, (1e-6, 0.0, 20.01))]
    assert _axis_tilt_mrad(concentric, axis) is None  # 잴 것이 없다 — 0(통과)이 아니다 (리뷰 R4)
    tilted = [sphere(0.0, 20.0, (0.0, 0.0, 20.0)), sphere(3.0, -30.0, (0.02, 0.0, -27.0))]  # 퍼짐 23.5 mm → 실제 기울기 0.43 mrad
    assert _axis_tilt_mrad(tilted, axis) == pytest.approx(1e3 * math.atan2(0.02, 47.0), rel=1e-9)


def test_concentric_meniscus_reports_the_axis_tilt_as_unmeasurable(ocp, tmp_path):
    """동심 메니스커스(두 구의 중심이 같다, 평면 없음)는 축 기울기를 잴 수 없다 (리뷰 R4).

    옛 코드는 0 mrad `axis_tilt` 항목으로 통과를 암시했다. 이제 그 항목을 만들지 않고 `message`로 알리며,
    리포트(INFO 줄)와 CSV(message 열, axis_tilt 행 없음)에 그대로 나온다.
    """
    from zmx_optics3d.io.cross_check_csv import CrossCheckEntry, csv_text
    from zmx_optics3d.io.import_report import SEVERITY_INFO, cross_check_problems
    from zmx_optics3d.io.step_reader import read_step
    from zmx_optics3d.scene.step_align import STATUS_OK, TILT_UNMEASURABLE, align_and_compare

    radii, thicknesses, rim = (20.0, 18.0), (2.0,), 5.0  # 중심이 모두 z = 20
    body = read_step(L.write_step(L.lens(radii, thicknesses, rim), tmp_path / "meniscus.step"), check_walls=False)
    rx = L.prescription(radii=radii, thicknesses=thicknesses, glasses=("N-BK7",), semi_diameter=4.5, mema=rim)
    result = align_and_compare(rx, body)
    assert result.alignment.axis_tilt_mrad is None
    assert result.status == STATUS_OK, result.warnings()
    assert "axis_tilt" not in [delta.item for delta in result.deltas]
    assert result.message == TILT_UNMEASURABLE
    assert any(p.severity == SEVERITY_INFO and p.message == TILT_UNMEASURABLE for p in cross_check_problems(result))
    rows = list(csv.DictReader(io.StringIO(csv_text([CrossCheckEntry(result)]))))
    assert rows and all(row["message"] == TILT_UNMEASURABLE and row["item"] != "axis_tilt" for row in rows)

    # 대조: 32-299(구면 중심이 흩어져 있다)는 기울기를 재고 message는 비어 있다
    measured = align_and_compare(_rx(), _body(tmp_path))
    assert measured.alignment.axis_tilt_mrad is not None and measured.message == ""
    assert "axis_tilt" in [delta.item for delta in measured.deltas]
