# ruff: noqa: E501
"""p0-v-preview independent E8 check (plan 412, AC-57, AC-58), written before reading the lane's E8 script and result.

Own OCP code only: four families of about 2 MB that stress what a real mount has (helical threads, a diamond knurl of many
small planar faces, fillets on hole rims, a dense hole plate). For each: file size, read and mesh time, triangles over a
deflection ladder, sag measured on the triangles themselves, bounding boxes by three definitions, a STEP write/read
round trip of the B-rep vertices, and a mesh cache read. The parent never imports OCP; the child does, in its own process.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e8.py all
Files go to %LOCALAPPDATA%/optray/bench_p0/verify_e8.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
OUT = Path(os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "verify_e8"
LADDER = (0.02, 0.05, 0.1, 0.2, 0.5)
ANGULAR = 0.5


def _copy(shape, dx, dy):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dy, 0.0))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    b = BRep_Builder()
    c = TopoDS_Compound()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def _write(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer

    w = STEPControl_Writer()
    if w.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("transfer failed")
    if w.Write(str(path)) != IFSelect_RetDone:
        raise ValueError("write failed")


def screw(radius=3.0, pitch=1.0, turns=12.0):
    """A screw: core cylinder plus a helical swept triangular thread, the way a vendor's true-thread model has it."""
    from OCP.BRep import BRep_Builder  # noqa: F401
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
    from OCP.BRepLib import BRepLib
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
    from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d

    depth = 0.6 * pitch
    core_r = radius - depth
    surf = Geom_CylindricalSurface(gp_Ax3(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))), core_r)
    slope = gp_Dir2d(2.0 * math.pi, pitch)
    length = turns * math.hypot(2.0 * math.pi, pitch)
    arc = Geom2d_TrimmedCurve(Geom2d_Line(gp_Pnt2d(0.0, 0.0), slope), 0.0, length)
    edge = BRepBuilderAPI_MakeEdge(arc, surf).Edge()
    BRepLib.BuildCurve3d_s(edge)
    spine = BRepBuilderAPI_MakeWire(edge).Wire()
    poly = BRepBuilderAPI_MakePolygon()
    half = 0.45 * pitch
    poly.Add(gp_Pnt(core_r, 0.0, -half))
    poly.Add(gp_Pnt(radius, 0.0, 0.0))
    poly.Add(gp_Pnt(core_r, 0.0, half))
    poly.Close()
    pipe = BRepOffsetAPI_MakePipeShell(spine)
    pipe.SetMode(gp_Dir(0, 0, 1))
    pipe.Add(poly.Wire())
    pipe.Build()
    pipe.MakeSolid()
    core = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -pitch), gp_Dir(0, 0, 1)), core_r, (turns + 2.0) * pitch
    ).Shape()
    return _compound([core, pipe.Shape()])


def knurl(n_theta=44, n_z=9, radius=10.0, pitch=1.4, height=0.5):
    """A diamond knurl as a real mount's knob has it: four small planar triangles per cell, no shared geometry."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    faces = []

    def pt(i, j, r):
        a = 2.0 * math.pi * i / n_theta
        return gp_Pnt(r * math.cos(a), r * math.sin(a), j * pitch)

    for i in range(n_theta):
        for j in range(n_z):
            c = pt(i + 0.5, j + 0.5, radius + height)
            corners = [pt(i, j, radius), pt(i + 1, j, radius), pt(i + 1, j + 1, radius), pt(i, j + 1, radius)]
            for k in range(4):
                poly = BRepBuilderAPI_MakePolygon(corners[k], corners[(k + 1) % 4], c, True)
                faces.append(BRepBuilderAPI_MakeFace(poly.Wire(), True).Face())
    return _compound(faces)


def blended_block(n_holes=4):
    """A block with drilled holes whose rims carry fillets: toroidal and blend faces."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_CurveType
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    size = 12.0 * n_holes
    block = BRepPrimAPI_MakeBox(size, size, 10.0).Shape()
    for i in range(n_holes):
        for j in range(n_holes):
            hole = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(6 + 12 * i, 6 + 12 * j, -1), gp_Dir(0, 0, 1)), 2.5, 12.0
            ).Shape()
            block = BRepAlgoAPI_Cut(block, hole).Shape()
    fillet = BRepFilletAPI_MakeFillet(block)
    seen = []
    ex = TopExp_Explorer(block, TopAbs_EDGE)
    while ex.More():
        edge = TopoDS.Edge(ex.Current())
        ex.Next()
        if BRepAdaptor_Curve(edge).GetType() != GeomAbs_CurveType.GeomAbs_Circle:  # hole rims, not the seam lines
            continue
        if not any(edge.IsSame(other) for other in seen):
            seen.append(edge)
            fillet.Add(0.4, edge)
    fillet.Build()
    return fillet.Shape()


def hole_plate(n=30):
    """A breadboard: an n x n grid of counterbored holes, many small faces at one scale, a large span at another."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    pitch = 8.0
    plate = BRepPrimAPI_MakeBox(n * pitch, n * pitch, 6.0).Shape()
    tools = []
    for i in range(n):
        for j in range(n):
            x, y = pitch * (i + 0.5), pitch * (j + 0.5)
            tools.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, -1), gp_Dir(0, 0, 1)), 1.5, 8.0).Shape())
            tools.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, 3), gp_Dir(0, 0, 1)), 3.0, 4.0).Shape())
    return BRepAlgoAPI_Cut(plate, _compound(tools)).Shape()


def child_gen():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    plans = {
        "thread": lambda: _compound([_copy(screw(), 8.0 * i, 0.0) for i in range(14)]),
        "knurl": lambda: knurl(22, 5),  # about 2 MB
        "knurl8": lambda: knurl(),  # the same pattern at 7.6 MB: a knob as a vendor's file would have it
        "blend": lambda: _compound([_copy(blended_block(4), 60.0 * i, 0.0) for i in range(12)]),
        "holes": lambda: hole_plate(30),
    }
    for name, make in plans.items():
        start = time.perf_counter()
        shape = make()
        path = OUT / f"{name}.step"
        _write(shape, path)
        rows[name] = {"bytes": path.stat().st_size, "make_s": round(time.perf_counter() - start, 1)}
        print(json.dumps({name: rows[name]}), flush=True)
    print(json.dumps(rows))


def _read(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"read {path}")
    r.TransferRoots()
    return r.OneShape()


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    ex = TopExp_Explorer(shape, TopAbs_FACE)
    out = []
    while ex.More():
        out.append(TopoDS.Face(ex.Current()))
        ex.Next()
    return out


def _mesh_arrays(faces):
    """All triangles as node and index arrays, and the sag: the surface at each triangle's mean UV against its centroid."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location

    all_nodes, all_tris = [], []
    base = 0
    worst_sag, worst_face_tris = 0.0, 0
    sags = []
    for face in faces:
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        n, m = tri.NbNodes(), tri.NbTriangles()
        trsf = loc.Transformation()
        nodes = np.empty((n, 3))
        for i in range(n):
            p = tri.Node(i + 1).Transformed(trsf)
            nodes[i] = (p.X(), p.Y(), p.Z())
        idx = np.empty((m, 3), dtype=np.int64)
        for i in range(m):
            t = tri.Triangle(i + 1)
            idx[i] = (t.Value(1) - 1, t.Value(2) - 1, t.Value(3) - 1)
        all_nodes.append(nodes)
        all_tris.append(idx + base)
        base += n
        if tri.HasUVNodes():
            surf = BRep_Tool.Surface_s(face)
            step = max(1, m // 400)  # at most 400 triangles of a face, always its largest
            area = np.linalg.norm(
                np.cross(nodes[idx[:, 1]] - nodes[idx[:, 0]], nodes[idx[:, 2]] - nodes[idx[:, 0]]), axis=1
            )
            order = np.argsort(-area)
            picks = np.unique(np.concatenate([order[:20], np.arange(0, m, step)]))
            for k in picks:
                a, b, c = idx[k]
                ua, ub, uc = tri.UVNode(int(a + 1)), tri.UVNode(int(b + 1)), tri.UVNode(int(c + 1))
                p = surf.Value((ua.X() + ub.X() + uc.X()) / 3.0, (ua.Y() + ub.Y() + uc.Y()) / 3.0)
                cen = nodes[[a, b, c]].mean(axis=0)
                sag = math.dist((p.X(), p.Y(), p.Z()), cen)
                sags.append(sag)
                if sag > worst_sag:
                    worst_sag, worst_face_tris = sag, m
    nodes = np.concatenate(all_nodes) if all_nodes else np.zeros((0, 3))
    tris = np.concatenate(all_tris) if all_tris else np.zeros((0, 3), dtype=np.int64)
    return nodes, tris, worst_sag, worst_face_tris, len(sags)


def _boxes(shape, nodes):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    out = {}
    for label, fn in (
        ("Add_tri_true", lambda b: BRepBndLib.Add_s(shape, b, True)),
        ("Add_tri_false", lambda b: BRepBndLib.Add_s(shape, b, False)),
        ("AddOptimal_geom", lambda b: BRepBndLib.AddOptimal_s(shape, b, False, False)),
    ):
        box = Bnd_Box()
        fn(box)
        lo, hi = box.CornerMin(), box.CornerMax()
        out[label] = [round(v, 7) for v in (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())]
    out["mesh_vertices"] = [round(float(v), 7) for v in (*nodes.min(axis=0), *nodes.max(axis=0))]
    return out


def child_measure(names, ladder):
    import numpy as np
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    out = {}
    for name in names:
        path = OUT / f"{name}.step"
        row = {"bytes": path.stat().st_size, "ladder": []}
        start = time.perf_counter()
        shape = _read(path)
        row["read_s"] = round(time.perf_counter() - start, 2)
        faces = _faces(shape)
        row["faces"] = len(faces)
        for d in ladder:
            BRepTools.Clean_s(shape)
            start = time.perf_counter()
            BRepMesh_IncrementalMesh(shape, d, False, ANGULAR, False)
            mesh_s = time.perf_counter() - start
            nodes, tris, sag, tris_in_face, n_sag = _mesh_arrays(faces)
            cell = {
                "d": d,
                "mesh_s": round(mesh_s, 2),
                "triangles": int(tris.shape[0]),
                "sag_max_mm": round(sag, 4),
                "sag_over_d": round(sag / d, 2),
                "n_sampled": n_sag,
            }
            row["ladder"].append(cell)
            print(json.dumps({name: cell}), flush=True)
        # cache: save and load the finest mesh that holds 800k triangles, as flat arrays
        cache = OUT / f"{name}.npz"
        np.savez(cache, nodes=nodes.astype(np.float64), tris=tris.astype(np.int32))
        start = time.perf_counter()
        with np.load(cache) as z:
            back_n, back_t = z["nodes"], z["tris"]
        row["cache_read_ms"] = round(1e3 * (time.perf_counter() - start), 1)
        row["cache_exact"] = bool(np.array_equal(back_n, nodes) and np.array_equal(back_t, tris))
        row["boxes_last_d"] = _boxes(shape, nodes)
        # STEP round trip: the B-rep vertices after a write and a read
        back = OUT / f"{name}_rt.step"
        _write(shape, back)
        again = _read(back)

        def vertices(s):
            from OCP.BRep import BRep_Tool

            ex = TopExp_Explorer(s, TopAbs_VERTEX)
            pts = []
            while ex.More():
                p = BRep_Tool.Pnt_s(TopoDS.Vertex(ex.Current()))
                pts.append((p.X(), p.Y(), p.Z()))
                ex.Next()
            return np.asarray(pts)

        a, b = vertices(shape), vertices(again)
        row["roundtrip_vertex_count"] = [int(a.shape[0]), int(b.shape[0])]
        if a.shape == b.shape:
            row["roundtrip_vertex_max_mm"] = float(np.abs(a - b).max())
        print(json.dumps({name: {k: v for k, v in row.items() if k != "ladder"}}), flush=True)
        out[name] = row
    print("RESULT " + json.dumps(out))


LANE_FILES = Path(os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "e8" / "p0-step" / "files"


def child_lane():
    """Five files of the lane read and meshed by this file's code: triangles and sag at the lane's settings. Then a
    sphere against its closed form, and analytic parts through a STEP write and read, in mm and in m."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    from OCP.Interface import Interface_Static
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    plan = [
        ("plates", 0.02, 0.2),
        ("knobs", 0.02, 0.2),
        ("screws", 0.02, 0.2),
        ("mixed", 0.02, 0.2),
        ("dense", 0.64, 1.0),
    ]
    for name, d, ang in plan:
        path = LANE_FILES / f"{name}-2000000.step"
        start = time.perf_counter()
        shape = _read(path)
        read_s = time.perf_counter() - start
        faces = _faces(shape)
        start = time.perf_counter()
        BRepMesh_IncrementalMesh(shape, d, False, ang, False)
        mesh_s = time.perf_counter() - start
        nodes, tris, sag, _, n_sag = _mesh_arrays(faces)
        cell = {
            "bytes": path.stat().st_size,
            "faces": len(faces),
            "d": d,
            "ang": ang,
            "read_s": round(read_s, 2),
            "mesh_s": round(mesh_s, 2),
            "triangles": int(tris.shape[0]),
            "sag_max_mm": round(sag, 4),
            "sag_over_d": round(sag / d, 2),
            "n_sampled": n_sag,
        }
        print(json.dumps({name: cell}), flush=True)
    # sphere: R - |centroid| is exact, no surface evaluation in it
    for r, d, ang in (
        (20.0, 0.02, 0.2),
        (20.0, 0.02, 1.0),
        (20.0, 0.05, 1.0),
        (20.0, 0.2, 1.0),
        (20.0, 0.64, 1.0),
        (5.0, 0.02, 1.0),
        (5.0, 0.1, 1.0),
    ):
        sphere = BRepPrimAPI_MakeSphere(r).Shape()
        BRepMesh_IncrementalMesh(sphere, d, False, ang, False)
        worst, count = 0.0, 0
        for face in _faces(sphere):
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            pts = np.array(
                [[tri.Node(i + 1).X(), tri.Node(i + 1).Y(), tri.Node(i + 1).Z()] for i in range(tri.NbNodes())]
            )
            idx = np.array([[tri.Triangle(i + 1).Value(k + 1) - 1 for k in range(3)] for i in range(tri.NbTriangles())])
            cen = pts[idx].mean(axis=1)
            worst = max(worst, float((r - np.linalg.norm(cen, axis=1)).max()))
            count += idx.shape[0]
        cell = {
            "r": r,
            "d": d,
            "ang": ang,
            "triangles": count,
            "centroid_sag_mm": round(worst, 5),
            "sag_over_d": round(worst / d, 2),
        }
        print(json.dumps({"sphere": cell}), flush=True)
    # analytic round trip: a box with known corners under a known pose, baked or located, in mm and in m
    corners = np.array([[x, y, z] for x in (0.0, 30.0) for y in (0.0, 20.0) for z in (0.0, 10.0)])
    angle, axis = math.radians(137.5), np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross
    offset = np.array([500.0, -300.0, 200.0])
    exact = corners @ rot.T + offset
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1.0, 2.0, 3.0)), angle)
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(*offset))
    trsf = move.Multiplied(trsf)
    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    shapes = {"baked": BRepBuilderAPI_Transform(box, trsf, True).Shape(), "located": box.Moved(TopLoc_Location(trsf))}
    for unit in ("MM", "M"):
        Interface_Static.SetCVal_s("write.step.unit", unit)
        for label, shape in shapes.items():
            path = OUT / f"rt_{label}_{unit}.step"
            _write(shape, path)
            back = _read(path)
            ex = TopExp_Explorer(back, TopAbs_VERTEX)
            pts = []
            while ex.More():
                q = BRep_Tool.Pnt_s(TopoDS.Vertex(ex.Current()))
                pts.append((q.X(), q.Y(), q.Z()))
                ex.Next()
            pts = np.asarray(pts)
            err = max(float(np.linalg.norm(pts - e, axis=1).min()) for e in exact)
            planted = max(float(np.linalg.norm(pts + 1e-5 - e, axis=1).min()) for e in exact)
            print(
                json.dumps(
                    {"roundtrip": {"unit": unit, "kind": label, "vertex_err_mm": err, "planted_1e-5_err_mm": planted}}
                ),
                flush=True,
            )
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    _write(hole_plate(19), OUT / "holes19.step")
    print(json.dumps({"holes19_bytes": (OUT / "holes19.step").stat().st_size}), flush=True)


def lane_importer_on_my_files():
    """The code under test, parent side: its importer and budget on my families, cold, one mesh thread."""
    import tempfile

    from proto import step_child as sc

    settings = sc.MeshSettings(linear_mm=0.02, angular_rad=0.2, budget=800_000)
    for name in ("thread", "knurl", "knurl8", "blend", "holes19", "holes"):
        path = OUT / f"{name}.step"
        with tempfile.TemporaryDirectory(dir=OUT, ignore_cleanup_errors=True) as cache:
            start = time.perf_counter()
            mesh = sc.import_step(path, cache, settings, threads=1, timeout_s=300.0)
            total = time.perf_counter() - start
            start = time.perf_counter()
            again = sc.import_step(path, cache, settings, threads=1, timeout_s=300.0)
            hit = time.perf_counter() - start
            report = mesh.report
            row = {
                "bytes": path.stat().st_size,
                "first_s": round(total, 2),
                "cache_ms": round(hit * 1e3, 1),
                "triangles": int(mesh.triangles.shape[0]),
                "same_on_hit": bool((again.vertices == mesh.vertices).all()),
            }
            row.update({k: report[k] for k in ("level", "budget_met", "linear_mm", "angular_rad") if k in report})
            print(json.dumps({name: row}), flush=True)
    print("parent has OCP:", "OCP" in sys.modules, flush=True)


def child_dist():
    """True distances, for the sag above: |S(mean UV) - centroid| is tangential as well near a pole, so it overstates.
    Torus and sphere by their closed forms at the lane's level 5 and level 0, knobs by projection of its worst triangles."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    from OCP.TopLoc import TopLoc_Location

    def triangles(face):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        trsf = loc.Transformation()
        pts = [tri.Node(i + 1).Transformed(trsf) for i in range(tri.NbNodes())]
        pts = np.array([[q.X(), q.Y(), q.Z()] for q in pts])
        idx = np.array([[tri.Triangle(i + 1).Value(k + 1) - 1 for k in range(3)] for i in range(tri.NbTriangles())])
        return tri, pts, idx

    for d, ang in ((0.64, 1.0), (0.02, 0.2)):
        for label, major, minor in (("torus 30/6", 30.0, 6.0), ("sphere 20", 0.0, 20.0)):
            shape = BRepPrimAPI_MakeTorus(major, minor).Shape() if major else BRepPrimAPI_MakeSphere(minor).Shape()
            BRepMesh_IncrementalMesh(shape, d, False, ang, False)
            worst_c, worst_e, count = 0.0, 0.0, 0
            for face in _faces(shape):
                _, pts, idx = triangles(face)
                cen = pts[idx].mean(axis=1)
                mids = 0.5 * (pts[idx] + pts[idx[:, [1, 2, 0]]]).reshape(-1, 3)

                def dist(q, major=major, minor=minor):
                    if major:
                        return np.abs(np.hypot(np.hypot(q[:, 0], q[:, 1]) - major, q[:, 2]) - minor)
                    return np.abs(np.linalg.norm(q, axis=1) - minor)

                worst_c, worst_e = max(worst_c, float(dist(cen).max())), max(worst_e, float(dist(mids).max()))
                count += idx.shape[0]
            cell = {
                "d": d,
                "ang": ang,
                "triangles": count,
                "centroid_mm": round(worst_c, 4),
                "edge_mid_mm": round(worst_e, 4),
            }
            print(json.dumps({label: cell}), flush=True)
    # the lane's dense file at its level 5: the longest edges of its triangles, projected on their own surface
    shape = _read(LANE_FILES / "dense-2000000.step")
    BRepMesh_IncrementalMesh(shape, 0.64, False, 1.0, False)
    rows = []
    for face in _faces(shape):
        tri, pts, idx = triangles(face)
        surf = BRep_Tool.Surface_s(face)
        edge = np.linalg.norm(pts[idx] - pts[idx[:, [1, 2, 0]]], axis=2).max(axis=1)
        for k in np.argsort(-edge)[:8]:
            cen = pts[idx[k]].mean(axis=0)
            mids = 0.5 * (pts[idx[k]] + pts[idx[k][[1, 2, 0]]])
            rows.extend((float(edge[k]), q, surf) for q in (cen, *mids))
    true = [GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, r[1])), r[2]).LowerDistance() for r in rows]
    print(
        json.dumps(
            {
                "dense": {
                    "points": len(true),
                    "true_distance_max": round(max(true), 4),
                    "rms": round(float(np.sqrt(np.mean(np.square(true)))), 4),
                    "longest_edge_mm": round(max(r[0] for r in rows), 2),
                }
            }
        ),
        flush=True,
    )
    shape = _read(LANE_FILES / "knobs-2000000.step")
    BRepMesh_IncrementalMesh(shape, 0.02, False, 0.2, False)
    rows = []
    for face in _faces(shape):
        tri, pts, idx = triangles(face)
        surf = BRep_Tool.Surface_s(face)
        for k in np.arange(0, idx.shape[0], max(1, idx.shape[0] // 40)):
            a, b, c = idx[k]
            ua, ub, uc = tri.UVNode(int(a + 1)), tri.UVNode(int(b + 1)), tri.UVNode(int(c + 1))
            q = surf.Value((ua.X() + ub.X() + uc.X()) / 3.0, (ua.Y() + ub.Y() + uc.Y()) / 3.0)
            cen = pts[[a, b, c]].mean(axis=0)
            rows.append((math.dist((q.X(), q.Y(), q.Z()), cen), cen, surf))
    rows.sort(key=lambda r: -r[0])
    true = [GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, r[1])), r[2]).LowerDistance() for r in rows[:300]]
    print(
        json.dumps(
            {
                "knobs": {
                    "uv_sag_max": round(rows[0][0], 4),
                    "true_distance_of_those_300_max": round(max(true), 5),
                    "sampled": len(rows),
                }
            }
        ),
        flush=True,
    )


def lane_threads_on_breadboard():
    """holes19 through the lane's importer at 1 and 4 mesh threads, its own report's splits."""
    import tempfile

    from proto import step_child as sc

    settings = sc.MeshSettings(linear_mm=0.02, angular_rad=0.2, budget=800_000)
    for threads in (1, 4):
        with tempfile.TemporaryDirectory(dir=OUT, ignore_cleanup_errors=True) as cache:
            start = time.perf_counter()
            mesh = sc.import_step(OUT / "holes19.step", cache, settings, threads=threads, timeout_s=300.0)
            first = time.perf_counter() - start
            splits = {k: v for k, v in mesh.report.items() if isinstance(v, float) and k.endswith("_s")}
            print(
                json.dumps(
                    {
                        "holes19": {
                            "threads": threads,
                            "first_s": round(first, 2),
                            "triangles": int(mesh.triangles.shape[0]),
                            **splits,
                        }
                    }
                ),
                flush=True,
            )


def run_child(mode, *args):
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, __file__, "--child", mode, *args], env=env, text=True, encoding="utf-8", check=False
    )


def main(argv):
    if argv and argv[0] == "--child":
        if argv[1] == "gen":
            child_gen()
        elif argv[1] == "lane":
            child_lane()
        elif argv[1] == "dist":
            child_dist()
        else:
            child_measure(argv[2].split(","), [float(x) for x in argv[3].split(",")])
        return
    import common

    if "OCP" in sys.modules:
        raise RuntimeError("the parent must not import OCP")
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what = argv[0] if argv else "measure"
    names = argv[1] if len(argv) > 1 else "thread,knurl,knurl8,blend,holes"
    ladder = argv[2] if len(argv) > 2 else ",".join(str(d) for d in LADDER)
    with common._thread_limits(1) if short else common.cpu_slots(1):
        if what in ("gen", "all"):
            run_child("gen")
        if what in ("measure", "all"):
            run_child("measure", names, ladder)
        if what == "lane":  # after reading the lane's result: its files, its importer
            run_child("lane")
            lane_importer_on_my_files()
        if what == "dist":
            run_child("dist")
            lane_threads_on_breadboard()
    print("parent has OCP:", "OCP" in sys.modules)


if __name__ == "__main__":
    main(sys.argv[1:])
