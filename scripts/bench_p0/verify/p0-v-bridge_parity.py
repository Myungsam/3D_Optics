"""Verifier p0-v-bridge, E1b parity: a mirror is a reflection of space, tested with a beam that has no symmetry.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_parity.py`` (everything, one slot), or one piece with
``--short --scene NAME --model ray --base id [--planted] [--n 256]``, ``--short --row "row 1" --model thin``.

Physical argument. Flat mirrors in air do not change the beam, they only reflect space. So the field at a bench point p
equals the free-space field at the point p_u got by reflecting p back through the mirrors, last mirror first. The free
field is known in closed form: a sum of three Gaussian lobes with different amplitudes, pistons and tilts (no
symmetry in
x, y, or under a half turn), each an exact paraxial solution. No part of this reference reads a bridge frame except the
field's own frame, which says where the pixels of ``arm.field`` are in the bench, and that is the thing under test.

Planted defects: output flipped in x, in y, turned by 180 degrees, and the mirrors unfolded in the wrong order, each
read
through the same estimator.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from proto.bridge import (  # noqa: E402
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    build_path_system,
    frame_at,
    pipeline,
    rigid,
    run_arm,
)
from proto.compose import Arm as ComposeArm  # noqa: E402
from proto.compose import Detector as ComposeDetector  # noqa: E402
from proto.compose import evaluate_arm  # noqa: E402

from optray.contracts.optics_types import Frame  # noqa: E402
from optray.contracts.source_imaging_types import LaserSource  # noqa: E402
from optray.contracts.wave_types import Field, GridSpec, pilot_from_waist  # noqa: E402

WL = 0.6328
K = 2.0 * math.pi / (WL * 1e-3)
LOBES = (  # x0, y0, w, amplitude, piston, tilt x, tilt y
    (2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0),
    (0.0, 3.0, 0.6, 0.7, 1.0, 1.5e-3, 0.0),
    (-1.5, -1.5, 0.4, 0.45, -2.0, 0.0, -2.0e-3),
)
ROW_LOBES = ((0.5, 0.3, 1.0, 1.0, 0.0, 0.0, 0.0),)


def free_field(xs, ys, z, lobes):
    """Closed-form paraxial field at source-frame coordinates, envelope about exp(-i k z)."""
    out = np.zeros(np.broadcast_shapes(xs.shape, ys.shape, z.shape), dtype=np.complex128)
    for x0, y0, w, amp, piston, ax, ay in lobes:
        zr = K * w * w / 2.0
        q = z + 1j * zr
        xc, yc = x0 + ax * z, y0 + ay * z
        r2 = (xs - xc) ** 2 + (ys - yc) ** 2
        tilt = -1j * K * (ax * (xs - x0) + ay * (ys - y0)) + 1j * K * (ax * ax + ay * ay) * z / 2.0
        out += amp * np.exp(1j * piston) * (1j * zr / q) * np.exp(-1j * K * r2 / (2.0 * q) + tilt)
    return out


def geometry(dirs, lengths, base):
    """Mirrors that turn the source axis through the unit directions ``dirs``. Returns positions, normals, the "
    "detector."""
    src = base[:3, 3] + base[:3, :3] @ np.array([0.0, 0.0, 0.0])
    d = base[:3, :3] @ np.array([0.0, 0.0, 1.0])
    p = src
    positions, normals = [], []
    for target, length in zip(dirs, lengths[:-1], strict=True):
        t = base[:3, :3] @ (np.asarray(target, float) / np.linalg.norm(target))
        p = p + length * d
        n = d - t
        n = n / np.linalg.norm(n)
        positions.append(p)
        normals.append(n)
        d = d - 2.0 * float(d @ n) * n
    det = p + lengths[-1] * d
    return positions, normals, det, d


def unfold(p, positions, normals, order=None):
    """Reflect bench points (..., 3) back through the mirrors, last mirror first (``order`` overrides that)."""
    idx = range(len(positions) - 1, -1, -1) if order is None else order
    out = p
    for i in idx:
        depth = (out - positions[i]) @ normals[i]
        out = out - 2.0 * depth[..., None] * normals[i]
    return out


def run(dirs, lengths, base, model, n, lobes, pilot_w, tilt_det=None, radius=None):
    positions, normals, det, d_out = geometry(dirs, lengths, base)
    normal_det = d_out if tilt_det is None else d_out + np.asarray(tilt_det, float)
    source = BenchSource(LaserSource(WL, (pilot_w, pilot_w), 0.0, (1.0, 1.0)), base)
    elements = [Mirror(p, m, radius, f"M{i}") for i, (p, m) in enumerate(zip(positions, normals, strict=True))]
    elements.append(Detector(det, normal_det))
    path = build_path_system(elements, source)
    if isinstance(path, BridgeRejected):
        raise RuntimeError(f"{path.code}: {path.reason}")
    grid = GridSpec(n=n, preview_n=n, n_max=n)
    plane = pipeline(path, grid, model).input_plane()
    src = path.source
    pilot = pilot_from_waist(src.w0_mm, (src.waist_s_mm,) * 2, plane.s_mm, plane.n, WL, plane.frame)
    ny, nx = plane.shape
    x = (np.arange(nx) - nx // 2)[None, :] * plane.dx_mm
    y = (np.arange(ny) - ny // 2)[:, None] * plane.dy_mm
    z0 = plane.s_mm - src.waist_s_mm
    u0 = free_field(x, y, np.full_like(x + y, z0), lobes)
    field_in = Field(
        u0.astype(np.complex64), plane.dx_mm, plane.dy_mm, WL, plane.n, plane.s_mm, "plane", None, None, plane.frame
    )
    arm = run_arm(path, grid, model, input_field=(field_in, pilot))
    if isinstance(arm, BridgeRejected):
        raise RuntimeError(f"{arm.code}: {arm.reason}")
    return arm, positions, normals, base


def field_points(f):
    m = np.asarray(f.frame.matrix, dtype=np.float64)
    ny, nx = f.u.shape
    x = (np.arange(nx) - nx // 2) * f.dx
    y = (np.arange(ny) - ny // 2) * f.dy
    xx, yy = np.meshgrid(x, y)
    pts = m[:3, 3] + xx[..., None] * m[:3, 0] + yy[..., None] * m[:3, 1]
    return pts, xx, yy


def total(f):
    u = np.asarray(f.u, dtype=np.complex128)
    if f.representation == "plane":
        return u
    _, xx, yy = field_points(f)
    q = np.linalg.inv(np.asarray(f.ref_Q)).real
    return u * np.exp(-0.5j * f.k0_per_mm * (q[0, 0] * xx * xx + (q[0, 1] + q[1, 0]) * xx * yy + q[1, 1] * yy * yy))


def score(arm, positions, normals, base, lobes, order=None, array_op=None):
    """(rel L2 complex after removing a global phase and scale, rel L2 of intensity) against the unfolded closed "
    "form."""
    f = arm.field
    pts, _, _ = field_points(f)
    pu = unfold(pts, positions, normals, order)
    local = (pu - base[:3, 3]) @ base[:3, :3]  # source-frame coordinates: rows are local x, y, z
    want = free_field(local[..., 0], local[..., 1], local[..., 2], lobes)
    got = total(f)
    if array_op is not None:
        got = array_op(got)
    if float(np.max(np.abs(want))) < 1e-150:  # the unfolded pattern left the window: nothing to compare, a miss
        return math.inf, math.inf
    c = np.vdot(got, want) / np.vdot(got, got)
    return float(np.linalg.norm(c * got - want) / np.linalg.norm(want)), float(
        np.linalg.norm(np.abs(c * got) ** 2 - np.abs(want) ** 2) / np.linalg.norm(np.abs(want) ** 2)
    )


def centroid_gap_px(arm, positions, normals, base, lobe):
    """One lobe: bench centroid of the field against the ray of that lobe reflected off the mirrors, in pixels."""
    x0, y0, _, _, _, ax, ay = lobe
    r = base[:3, :3]
    p = base[:3, 3] + r @ np.array([x0, y0, 0.0])
    d = r @ np.array([ax, ay, 1.0])
    d = d / np.linalg.norm(d)
    for pos, nrm in zip(positions, normals, strict=True):
        t = float((pos - p) @ nrm) / float(d @ nrm)
        p = p + t * d
        d = d - 2.0 * float(d @ nrm) * nrm
    f = arm.field
    m = np.asarray(f.frame.matrix, dtype=np.float64)
    t = float((m[:3, 3] - p) @ m[:3, 2]) / float(d @ m[:3, 2])
    hit = p + t * d
    pts, _, _ = field_points(f)
    w = np.abs(total(f)) ** 2
    c = (w[..., None] * pts).sum(axis=(0, 1)) / w.sum()
    return float(np.max(np.abs((c - hit) @ m[:3, :2]))) / f.dx


SCENES = {
    # the plan row: x tilts only, every fold in the y-z plane
    "row 1": (((0, 1, 0),), (50.0, 50.0)),
    "row 2": (((0, 1, 0), (0, 0, 1)), (50.0, 50.0, 50.0)),
    "row 3": (((0, 1, 0), (0, 0, 1), (0, 1, 0)), (50.0, 50.0, 50.0, 50.0)),
    # non-coplanar folds, which turn the image about the axis, and other incidence angles
    "corner 3": (((0, 1, 0), (1, 0, 0), (0, 0, -1)), (60.0, 70.0, 80.0, 90.0)),
    "periscope 2": (((1, 0, 0), (1, 1, 1)), (40.0, 90.0, 60.0)),
    "shallow 2": (((0.3, 0.2, 1), (0.5, -0.4, 1)), (80.0, 120.0, 70.0)),
    "steep 3": (((0, 0.9, -0.5), (0.8, 0.1, 0.6), (-0.3, 0.5, 0.8)), (50.0, 60.0, 70.0, 50.0)),
    "retro 4": (((0, 1, 0), (0, 0, -1), (1, 0, 0), (0, 0, 1)), (50.0, 40.0, 60.0, 30.0, 50.0)),
}
BIG = rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))


def flip_x(a):
    return np.roll(a[:, ::-1], 1, axis=1)


def flip_y(a):
    return np.roll(a[::-1, :], 1, axis=0)


def half_turn(a):
    return flip_x(flip_y(a))


def arg(flag: str, default: str | None = None) -> str | None:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def asym_case(name: str, model: str, base_name: str, n: int, planted: bool) -> None:
    dirs, lengths = SCENES[name]
    base = BIG @ frame_at((0.0, 0.0, -50.0)) if base_name == "big" else frame_at((0.0, 0.0, -50.0))
    arm, pos, nrm, b = run(dirs, lengths, base, model, n, LOBES, 2.5)
    c_err, i_err = score(arm, pos, nrm, b, LOBES)
    print(
        f"{name:12s} {model:5s} {base_name:4s} n={n} complex {c_err:.2e}  intensity {i_err:.2e}  dx {arm.field.dx:.4f}"
    )
    if planted:
        row = "   planted, same estimator:"
        for label, op in (("flip x", flip_x), ("flip y", flip_y), ("half turn", half_turn)):
            row += f" {label} {score(arm, pos, nrm, b, LOBES, array_op=op)[0]:.2e}"
        if len(pos) > 1:
            row += f" | wrong mirror order {score(arm, pos, nrm, b, LOBES, order=list(range(len(pos))))[0]:.2e}"
        print(row)


def row_case(name: str, model: str) -> None:
    dirs, lengths = SCENES[name]
    arm, pos, nrm, b = run(dirs, lengths, frame_at((0.0, 0.0, -50.0)), model, 256, ROW_LOBES, 1.0)
    gap = centroid_gap_px(arm, pos, nrm, b, ROW_LOBES[0])
    c_err, _ = score(arm, pos, nrm, b, ROW_LOBES)
    flip = score(arm, pos, nrm, b, ROW_LOBES, array_op=flip_y)[0]
    flipx = score(arm, pos, nrm, b, ROW_LOBES, array_op=flip_x)[0]
    print(
        f"plan {name:6s} {model:5s} centroid vs ray {gap:.2e} px (limit 0.1)  complex {c_err:.2e}  "
        f"planted flip y {flip:.2e}, flip x {flipx:.2e}  dx {arm.field.dx:.4f}"
    )


def compose_case(name: str, model: str, tilt_deg: float, turn_deg: float) -> None:
    """Through ``compose`` onto a tilted, turned detector, against the closed form with its absolute phase: nothing is
    removed, so OPL, the reference path, Gouy and parity all have to be right at every pixel at once."""
    dirs, lengths = SCENES[name]
    base = frame_at((0.0, 0.0, -50.0))
    arm, pos, nrm, b = run(dirs, lengths, base, model, 512, LOBES, 2.5)
    m = np.asarray(arm.field.frame.matrix, dtype=np.float64)
    a = math.radians(tilt_deg)
    normal = math.cos(a) * m[:3, 2] + math.sin(a) * (m[:3, 0] + 0.5 * m[:3, 1]) / math.hypot(1.0, 0.5)
    c = math.radians(turn_deg)
    x_hint = math.cos(c) * m[:3, 0] + math.sin(c) * m[:3, 1]
    frame = frame_at(m[:3, 3], normal, x_hint)
    det = ComposeDetector(Frame(tuple(tuple(float(v) for v in row) for row in frame)), 256, 256, 0.047, 0.047)
    at = evaluate_arm(ComposeArm(arm.field, arm.opl_mm), det)
    got = np.asarray(at.u(), dtype=np.complex128)
    xs = (np.arange(256) - 128) * 0.047
    xx, yy = np.meshgrid(xs, xs)
    pts = frame[:3, 3] + xx[..., None] * frame[:3, 0] + yy[..., None] * frame[:3, 1]
    pu = unfold(pts, pos, nrm)
    local = (pu - b[:3, 3]) @ b[:3, :3]
    bare = free_field(local[..., 0], local[..., 1], local[..., 2], LOBES) * np.exp(-1j * K * local[..., 2])
    want = bare * math.sqrt(
        abs(float(frame[:3, 2] @ m[:3, 2]))
    )  # irradiance on the detector: sqrt(cos theta) in amplitude
    absolute = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    flip_u = np.asarray(at.u(), dtype=np.complex128)[::-1, :]
    flipped = float(np.linalg.norm(flip_u - want) / np.linalg.norm(want))
    quarter = np.asarray(at.u(opl_mm=arm.opl_mm + WL * 1e-3 / 4.0), dtype=np.complex128)
    print(
        f"compose {name:10s} {model:5s} detector tilt {tilt_deg:g} turn {turn_deg:g}: absolute complex rel L2 "
        f"{absolute:.2e}; "
        f"planted array flip {flipped:.2e}, planted OPL + lambda/4 "
        f"{np.linalg.norm(quarter - want) / np.linalg.norm(want):.2e}, "
        f"without sqrt(cos theta) {np.linalg.norm(got - bare) / np.linalg.norm(bare):.2e}; warnings {list(at.warnings)}"
    )


def lane_estimator() -> None:
    """E1b's own estimator as the thing tested, under flips it did not plant: xi alone, and the half turn."""
    import e1_b_parity as lane

    changes = (
        ("clean", None),
        ("flip eta (lane's)", lambda xi, eta: (xi, -eta)),
        ("flip xi", lambda xi, eta: (-xi, eta)),
        ("half turn", lambda xi, eta: (-xi, -eta)),
    )
    for n in (1, 2):
        for reading in ("scene", "offset", "offset_orth", "both"):
            row = f"lane n={n} {reading:12s}"
            for label, change in changes:
                scene, beam = lane.reading_scene(n, reading)
                if change is None:
                    value = lane.measure("", scene, "thin", beam)["err_px"]
                else:
                    with lane.planted_coordinates(change):
                        value = lane.measure("", scene, "thin", beam)["err_px"]
                row += f"  {label} {value:.2e}"
            print(row + "  px (limit 0.1)")


def blind_case() -> None:
    """The lane's claim: with the source axis itself at (0.5, 0.3) the Gaussian sits on the chief and a flip is "
    "invisible."""
    centred = ((0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0),)
    for name in ("row 1", "row 3"):
        dirs, lengths = SCENES[name]
        base = frame_at((0.5, 0.3, -50.0))
        arm, pos, nrm, b = run(dirs, lengths, base, "ray", 256, centred, 1.0)
        clean = score(arm, pos, nrm, b, centred)[0]
        flip = score(arm, pos, nrm, b, centred, array_op=flip_y)[0]
        flipx = score(arm, pos, nrm, b, centred, array_op=flip_x)[0]
        print(
            f"blind {name}: row scene, source axis at (0.5, 0.3): clean {clean:.2e}, planted flip y {flip:.2e}, flip "
            f"x {flipx:.2e}"
        )


def signs_case() -> None:
    """A normal is a line: the opposite normal on every mirror and on the detector must give the same field."""
    dirs, lengths = SCENES["corner 3"]
    base = frame_at((0.0, 0.0, -50.0))
    positions, normals, det, d_out = geometry(dirs, lengths, base)
    source = BenchSource(LaserSource(WL, (2.5, 2.5), 0.0, (1.0, 1.0)), base)
    grid = GridSpec(n=256, preview_n=256, n_max=256)
    fields = []
    for sign in (1.0, -1.0):
        elements = [Mirror(p, sign * m, None, f"M{i}") for i, (p, m) in enumerate(zip(positions, normals, strict=True))]
        elements.append(Detector(det, sign * d_out))
        path = build_path_system(elements, source)
        arm = run_arm(path, grid, "ray")
        fields.append(arm.field)
    a, b = np.asarray(fields[0].u, np.complex128), np.asarray(fields[1].u, np.complex128)
    frame_gap = float(np.max(np.abs(np.asarray(fields[0].frame.matrix) - np.asarray(fields[1].frame.matrix))))
    print(
        f"signs: all normals reversed: field rel L2 {np.linalg.norm(a - b) / np.linalg.norm(a):.2e}, field frame gap "
        f"{frame_gap:.2e}"
    )


def main() -> None:
    if "--blind" in sys.argv:
        blind_case()
        return
    if "--lane" in sys.argv:
        lane_estimator()
        return
    if "--compose" in sys.argv:
        compose_case(arg("--compose"), arg("--model", "ray"), float(arg("--tilt", "0")), float(arg("--turn", "0")))
        return
    if "--signs" in sys.argv:
        signs_case()
        return
    n = int(arg("--n", "512"))
    if "--scene" in sys.argv:
        asym_case(arg("--scene"), arg("--model", "ray"), arg("--base", "id"), n, "--planted" in sys.argv)
        return
    if "--row" in sys.argv:
        row_case(arg("--row"), arg("--model", "ray"))
        return
    print(f"grid n = {n}; lobes {LOBES}")
    for name in SCENES:
        for model in ("thin", "ray"):
            for base_name in ("id", "big"):
                asym_case(name, model, base_name, n, model == "ray" and base_name == "id")
    for name in ("row 1", "row 2", "row 3"):
        for model in ("thin", "ray"):
            row_case(name, model)


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    with run_scope():
        main()
