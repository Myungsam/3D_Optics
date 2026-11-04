"""합성 렌즈 STEP·ZMX 생성기 (v0.7 M2 `test_step_align`·`test_step_recovery`).

벤더 파일을 쓰지 않고 OCP 불리언으로 렌즈 몸체를 만든다: 림 원통 ∩ 앞면 쪽 ∩ 뒷면 쪽.
면은 (정점 z, 부호 있는 반경 R — 곡률 중심 = 정점 + R, 평면은 inf)로 주고, 구면은 정점을 지나는 y축 둘레로
`tilt` rad만큼 기울일 수 있다(의도적 편차). 접합 렌즈는 두 몸체가 접합면 구를 **각자** 가진다(Edmund F15와 같은 중복).
OCP는 함수 안에서만 import한다(테스트는 `ocp` 픽스처로 설치를 확인한다).
"""

from __future__ import annotations

import math

import numpy as np

EDMUND_32299 = {"radii": (8.63, -5.29, -51.17), "thicknesses": (3.0, 0.8), "glasses": ("N-BAF10", "N-SF10"), "rim": 3.125, "diam": 2.8125}


def write_step(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert writer.Write(str(path)) == IFSelect_RetDone
    return path


def _transformed(shape, trsf):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _sag(z, radius, r):
    if math.isinf(radius):
        return z
    return z + radius - math.copysign(math.sqrt(radius * radius - r * r), radius)


def _side(z, radius, front: bool, tilt: float, span: tuple[float, float], rim: float):
    """면 뒤(front=True: 재료가 +z 쪽) 또는 앞(front=False: 재료가 −z 쪽)의 반공간·구 영역과 불리언 연산 종류."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

    if math.isinf(radius):
        big = 10.0 * rim + 100.0
        lo, hi = (z, span[1] + 1.0) if front else (span[0] - 1.0, z)
        region = BRepPrimAPI_MakeBox(gp_Pnt(-big, -big, lo), gp_Pnt(big, big, hi)).Shape()
        common = True
    else:
        region = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, z + radius), abs(radius)).Shape()
        # 앞면(재료 +z): R>0이면 구 안, R<0이면 구 밖. 뒷면(재료 −z)은 반대
        common = (radius > 0.0) == front
    if tilt:
        trsf = gp_Trsf()
        trsf.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, z), gp_Dir(0.0, 1.0, 0.0)), tilt)
        region = _transformed(region, trsf)
    return region, common


def element(front_z, front_r, back_z, back_r, rim, front_tilt=0.0, back_tilt=0.0):
    """렌즈 요소 하나(solid)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    zs = [front_z, back_z, _sag(front_z, front_r, rim), _sag(back_z, back_r, rim)]
    span = (min(zs), max(zs))
    shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, span[0] - 1.0), gp_Dir(0.0, 0.0, 1.0)), rim, span[1] - span[0] + 2.0).Shape()
    for z, radius, front, tilt in ((front_z, front_r, True, front_tilt), (back_z, back_r, False, back_tilt)):
        region, common = _side(z, radius, front, tilt, span, rim)
        shape = (BRepAlgoAPI_Common if common else BRepAlgoAPI_Cut)(shape, region).Shape()
    return shape


def lens(radii, thicknesses, rim, tilts=None, rims=None):
    """면 반경 열 + 두께 열 → 접합 렌즈(요소마다 solid, 컴파운드). 첫 면 정점 = 원점, +z = 광축."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    tilts = tilts or (0.0,) * len(radii)
    rims = rims or (rim,) * len(thicknesses)
    vertices = np.concatenate(([0.0], np.cumsum(thicknesses)))
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for k, element_rim in enumerate(rims):
        solid = element(vertices[k], radii[k], vertices[k + 1], radii[k + 1], element_rim, tilts[k], tilts[k + 1])
        builder.Add(compound, solid)
    return compound


def posed(shape, rotation, translation):
    """부품 로컬 → STEP 파일 좌표: p ↦ R·p + t."""
    from OCP.gp import gp_Mat, gp_Quaternion, gp_Trsf, gp_Vec

    rotation = np.asarray(rotation, dtype=float)
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Quaternion(gp_Mat(*rotation.ravel())))
    trsf.SetTranslationPart(gp_Vec(*map(float, translation)))
    return _transformed(shape, trsf)


def random_pose(seed: int) -> np.ndarray:
    """결정적 무작위 강체 자세 4×4."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    pose = np.eye(4)
    pose[:3, :3] = q
    pose[:3, 3] = rng.uniform(-80.0, 80.0, size=3)
    return pose


def posed_by(shape, pose: np.ndarray):
    return posed(shape, pose[:3, :3], pose[:3, 3])


def asphere_lens(curvature, conic, coeffs, rim, thickness, samples=161):
    """앞면 = 짝수 비구면을 보간한 B-spline(면 종류 bspline), 림 원통, 뒷면 평면. 앞면 정점 = 원점."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire, BRepBuilderAPI_NurbsConvert
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.GeomAbs import GeomAbs_SurfaceType
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    from OCP.OCP.collections import HArray1_gp_Pnt
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from zmx_optics3d.geometry.asphere_fit import even_asphere_sag

    rs = np.linspace(0.0, rim, samples)
    zs = even_asphere_sag(rs, curvature, conic, coeffs)
    points = HArray1_gp_Pnt(1, samples)
    for i, (r, z) in enumerate(zip(rs, zs)):
        points.SetValue(i + 1, gp_Pnt(float(r), 0.0, float(z)))
    interpolate = GeomAPI_Interpolate(points, False, 1e-12)
    interpolate.Perform()
    edge_z = float(zs[-1])
    wire = BRepBuilderAPI_MakeWire(
        BRepBuilderAPI_MakeEdge(interpolate.Curve()).Edge(),
        BRepBuilderAPI_MakeEdge(gp_Pnt(rim, 0.0, edge_z), gp_Pnt(rim, 0.0, thickness)).Edge(),
        BRepBuilderAPI_MakeEdge(gp_Pnt(rim, 0.0, thickness), gp_Pnt(0.0, 0.0, thickness)).Edge(),
        BRepBuilderAPI_MakeEdge(gp_Pnt(0.0, 0.0, thickness), gp_Pnt(0.0, 0.0, 0.0)).Edge(),
    ).Wire()
    solid = BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(wire, True).Face(), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2.0 * math.pi).Shape()
    reshape = BRepTools_ReShape()
    explorer = TopExp_Explorer(solid, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        if BRepAdaptor_Surface(face).GetType() == GeomAbs_SurfaceType.GeomAbs_SurfaceOfRevolution:
            reshape.Replace(face, BRepBuilderAPI_NurbsConvert(face, True).Shape())
        explorer.Next()
    return reshape.Apply(solid)


def zmx_text(radii, thicknesses, glasses, semi_diameter, mema=None, name="synthetic", unit="MM", after=10.0) -> str:
    """면 반경·두께·유리 → ZMX 본문(UTF-8). 모델유리 nd·vd를 넣어 카탈로그 없이도 부품이 만들어진다."""
    lines = ["VERS 1", "MODE SEQ", f"NAME {name}", f"UNIT {unit} X W X CM MR CPMM", "SURF 0", "  TYPE STANDARD", "  CURV 0.0", "  DISZ INFINITY"]
    gaps = list(thicknesses) + [after]
    for n, radius in enumerate(radii, start=1):
        curvature = 0.0 if math.isinf(radius) else 1.0 / radius
        lines += [f"SURF {n}", "  TYPE STANDARD", f"  CURV {curvature!r}", f"  DISZ {gaps[n - 1]!r}"]
        if n <= len(glasses):
            lines.append(f"  GLAS {glasses[n - 1]} 0 0 1.6 45.0 0 0 0 0 0 0")
        lines.append(f'  DIAM {semi_diameter!r} 1 0 0 1 ""')
        if mema is not None:
            lines.append(f'  MEMA {mema!r} 0 0 0 1 ""')
    lines += [f"SURF {len(radii) + 1}", "  TYPE STANDARD", "  DISZ 0"]
    return "\n".join(lines) + "\n"


def prescription(radii, thicknesses, glasses, semi_diameter, mema=None, name="synthetic"):
    from zmx_optics3d.io.zmx_parser import parse_zmx_text

    return parse_zmx_text(zmx_text(radii, thicknesses, glasses, semi_diameter, mema, name))
