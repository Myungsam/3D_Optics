"""Verifier p0-v-space: `accel.straight_path` against a reference that keeps the mirrors (asymmetric source, odd
counts).

The reference (`Unfolded`) reflects each detector point back through the arm's mirrors with this script's own code and
evaluates the closed-form beam of `p0-v-space_ref.py` there. It reads part positions and normals from the scene, as
data;
it does not import `references.py`. `surface_op.ray` is also run: the plan's brute force, the lane's own comparison.

The lanes close `straight_path` with `--brute` on S-T, S-TS, S-S at D1 only: even mirror counts, centred symmetric
emitters. Parity is what a straightened path can lose, so this runs an offset emitter grid and odd counts:

    uv run python scripts/bench_p0/verify/p0-v-space_straight.py parity   # D1 even, D2 odd, offset emitters
    uv run python scripts/bench_p0/verify/p0-v-space_straight.py mirrors  # e1b_parity(1, 2, 3): laser off axis, one arm
    uv run python scripts/bench_p0/verify/p0-v-space_straight.py tilt     # tilted mirrors, in and out of plane, 1-20
    mrad
    uv run python scripts/bench_p0/verify/p0-v-space_straight.py refuse   # which arms straighten, at which walk
    uv run python scripts/bench_p0/verify/p0-v-space_straight.py lens     # ideal lens behind a tilted mirror, decentred

Planted defect: `--flip-off` in `parity` drops the flip that an odd count needs; the estimator must catch it.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import accel  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto.bridge import BenchOptions, BridgeRejected  # noqa: E402
from proto.fringe_job import JobConfig, run_scene  # noqa: E402
from proto.scene_path import arm_path, resolved  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")

if os.environ.get("P0VS_SHORT"):  # a chunk under 20 s on a loaded PC needs no slot (bench-p0-verifiers.md)
    common.cpu_slots = lambda _n: contextlib.nullcontext()


class Unfolded:
    """One arm: the flat mirrors in path order, the arm coefficient, and the closed-form beam in the source's space."""

    def __init__(self, scene: bs.Scene, arm: bs.Arm) -> None:
        self.mirrors = []
        self.coeff = 1.0 + 0.0j
        for token in arm.path[:-1]:
            part_id, _, event = token.partition(":")
            part = scene.part(part_id)
            if event == "R":
                normal = np.asarray(part.normal, dtype=np.float64)
                self.mirrors.append((np.asarray(part.position, dtype=np.float64), normal / np.linalg.norm(normal)))
            if part.kind == "splitter":
                reflect = float(part.params.get("R", 0.5))
                self.coeff *= 1j * math.sqrt(reflect) if event == "R" else math.sqrt(1.0 - reflect)

    def to_source(self, points: np.ndarray) -> np.ndarray:
        """Light meets the mirrors first to last, so a detector point goes back through them last to first."""
        out = points
        for centre, normal in reversed(self.mirrors):
            out = out - 2.0 * ((out - centre) @ normal)[..., None] * normal
        return out


def detector_points(det: bs.Detector, n: int) -> np.ndarray:
    axis = ref.det_axis(n, det.half_width_mm)
    p = np.asarray(det.position, dtype=np.float64)
    u = np.asarray(det.u_axis, dtype=np.float64)
    normal = np.asarray(det.normal, dtype=np.float64)
    v = np.cross(normal, u)
    return p + axis[None, :, None] * u[None, None, :] + axis[:, None, None] * v[None, None, :]  # (ny, nx, 3)


def source_frame(src: bs.Source) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(src.direction, dtype=np.float64)
    x = np.asarray(src.x_axis, dtype=np.float64)
    return x, np.cross(z, x), z


def led_field(scene: bs.Scene, unf: Unfolded, points: np.ndarray, xe: float, ye: float) -> np.ndarray:
    """One emitter behind the scene's collimator COL, at unfolded detector points, with the arm coefficient."""
    src = scene.source
    lens = scene.part("COL")
    f = float(lens.params["f_mm"])
    ex, ey, ez = source_frame(src)
    delta = unf.to_source(points) - np.asarray(lens.position, dtype=np.float64)
    xi, eta, zeta = delta @ ex, delta @ ey, delta @ ez
    k = ref.k0(src.wl_um * 1e-3)
    zr = 0.5 * k * src.w_mm**2
    sx, sy = -xe / f, -ye / f
    c = math.sqrt(1.0 - sx * sx - sy * sy)
    q = zeta + 1j * zr
    r2 = (xi - xe - sx * zeta / c) ** 2 + (eta - ye - sy * zeta / c) ** 2
    common_phase = np.exp(-0.5j * k * (xe * xe + ye * ye) / f)
    return (
        unf.coeff
        * common_phase
        * (1j * zr / q)
        * np.exp(-0.5j * k * r2 / q)
        * np.exp(-1j * k * (sx * xi + sy * eta + c * zeta))
    )


def laser_field(scene: bs.Scene, unf: Unfolded, points: np.ndarray) -> np.ndarray:
    """A laser waist at the source, along its axis: no lens."""
    src = scene.source
    ex, ey, ez = source_frame(src)
    delta = unf.to_source(points) - np.asarray(src.position, dtype=np.float64)
    xi, eta, zeta = delta @ ex, delta @ ey, delta @ ez
    k = ref.k0(src.wl_um * 1e-3)
    zr = 0.5 * k * src.w_mm**2
    q = zeta + 1j * zr
    return unf.coeff * (1j * zr / q) * np.exp(-0.5j * k * (xi * xi + eta * eta) / q) * np.exp(-1j * k * zeta)


def led_reference(scene: bs.Scene, n: int, emitters: np.ndarray) -> dict[str, np.ndarray]:
    """The direct sum on the job's detector, for the arms at scene.detectors[0]."""
    det = scene.detectors[0]
    points = detector_points(det, n)
    arms = [Unfolded(scene, a) for a in scene.arms_at(det.id)]
    ia = np.zeros((n, n))
    ib = np.zeros((n, n))
    mutual = np.zeros((n, n), dtype=complex)
    for xe, ye in emitters:
        ua = led_field(scene, arms[0], points, float(xe), float(ye))
        ub = led_field(scene, arms[1], points, float(xe), float(ye))
        ia += np.abs(ua) ** 2
        ib += np.abs(ub) ** 2
        mutual += ua * np.conj(ub)
    count = emitters.shape[0]
    return {"ia": ia / count, "ib": ib / count, "mutual": mutual / count}


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def compare(job: fj.FringeResult, reference: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "ia": rel_l2(job.arm_intensity[0], reference["ia"]),
        "ib": rel_l2(job.arm_intensity[1], reference["ib"]),
        "mutual": rel_l2(job.mutual[(0, 1)], reference["mutual"]),
        "i": rel_l2(job.intensity, reference["ia"] + reference["ib"] + 2.0 * reference["mutual"].real),
    }


def compare_jobs(a: fj.FringeResult, b: fj.FringeResult) -> dict[str, float]:
    return {
        "i": rel_l2(a.intensity, b.intensity),
        "mutual": rel_l2(a.mutual[(0, 1)], b.mutual[(0, 1)]),
        "ia": rel_l2(a.arm_intensity[0], b.arm_intensity[0]),
    }


@contextlib.contextmanager
def offset_grid(dx: float, dy: float) -> Iterator[None]:
    original = fj.emitter_points
    calls = {"n": 0}

    def shifted(a: float, m: int) -> np.ndarray:
        calls["n"] += 1
        return original(a, m) + (dx if calls["n"] % 2 == 1 else dy)

    fj.emitter_points = shifted
    try:
        yield
    finally:
        fj.emitter_points = original


@contextlib.contextmanager
def no_flip() -> Iterator[None]:
    """Planted: the straight path forgets the flip of an odd mirror count."""
    original = accel._flip_y
    accel._flip_y = lambda u: u
    try:
        yield
    finally:
        accel._flip_y = original


def emitters_of(job: fj.FringeResult, scene: bs.Scene, offset: tuple[float, float]) -> np.ndarray:
    ax, ay = scene.source.emitter_mm
    gx = ref.midpoints(ax, job.m[0], offset[0])
    gy = ref.midpoints(ay, job.m[1], offset[1])
    xx, yy = np.meshgrid(gx, gy)
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def at_detector(scene: bs.Scene, which: int) -> bs.Scene:
    dets = scene.detectors
    return replace(scene, detectors=(dets[which], *(d for i, d in enumerate(dets) if i != which)))


def run_parity() -> dict[str, object]:
    out: dict[str, object] = {}
    offset = (0.05, 0.02)
    base = bs.s_s(bs.d_for_u_um(1.5, 0.2))
    with common.cpu_slots(1), offset_grid(*offset):
        for which, tag in ((0, "D1_even"), (1, "D2_odd")):
            scene = at_detector(base, which)
            config = JobConfig(field_n=128, det_n=256, m=(9, 5), promote=False)
            straight = run_scene(scene, replace(config, surface_model="straight"))
            ray = run_scene(scene, replace(config, surface_model="ray"))
            reference = led_reference(scene, 256, emitters_of(straight, scene, offset))
            row = {
                "n_mirrors": [len(Unfolded(scene, a).mirrors) for a in scene.arms_at(scene.detectors[0].id)],
                "straight_vs_reference": compare(straight, reference),
                "ray_vs_reference": compare(ray, reference),
                "straight_vs_ray": compare_jobs(straight, ray),
            }
            with no_flip():
                planted = run_scene(scene, replace(config, surface_model="straight"))
            row["planted_no_flip_vs_reference"] = compare(planted, reference)
            row["planted_no_flip_vs_ray"] = compare_jobs(planted, ray)
            out[tag] = row
            print(tag, json.dumps(row), flush=True)
    return out


def run_mirrors() -> dict[str, object]:
    """One arm, a laser off axis, 1 to 3 mirrors: e1b_parity. Centroid and field against the closed form."""
    out: dict[str, object] = {}
    for n_mirrors in (1, 2, 3):
        scene = bs.e1b_parity(n_mirrors)
        det = scene.detectors[0]
        n = det.n_px
        points = detector_points(det, n)
        truth = np.abs(laser_field(scene, Unfolded(scene, scene.arms[0]), points)) ** 2
        rows = {}
        for model in ("straight", "ray"):
            job = run_scene(scene, JobConfig(det_n=n, surface_model=model, promote=False))
            i = job.arm_intensity[0]
            axis = ref.det_axis(n, det.half_width_mm)
            centroid = [float((i.sum(axis=0) @ axis) / i.sum()), float((i.sum(axis=1) @ axis) / i.sum())]
            rows[model] = {"rel_l2": rel_l2(i, truth), "centroid_uv": centroid}
        axis = ref.det_axis(n, det.half_width_mm)
        rows["closed_centroid_uv"] = [
            float((truth.sum(axis=0) @ axis) / truth.sum()),
            float((truth.sum(axis=1) @ axis) / truth.sum()),
        ]
        straight_twin = accel.straight_path(arm_path(scene, scene.arms[0]))
        rows["straightened"] = straight_twin is not None
        out[f"n_mirrors={n_mirrors}"] = rows
        print(n_mirrors, json.dumps(rows), flush=True)
    return out


def tilted(scene: bs.Scene, part_id: str, axis: tuple[float, float, float], mrad: float) -> bs.Scene:
    parts = tuple(
        replace(p, normal=bs._rotated(p.normal, axis, mrad * 1e-3)) if p.id == part_id else p for p in scene.parts
    )
    return replace(scene, parts=parts)


def run_tilt() -> dict[str, object]:
    """M_B about z (the plan's bench tilt), M_A about x and about the mirror's own in-plane axis, 1 to 20 mrad."""
    out: dict[str, object] = {}
    offset = (0.05, 0.02)
    base = bs.s_s(bs.d_for_u_um(1.5, 0.2))
    cases = (
        ("M_B z 1 mrad", "M_B", bs.Z, 1.0),
        ("M_B z 5 mrad", "M_B", bs.Z, 5.0),
        ("M_B z 20 mrad", "M_B", bs.Z, 20.0),
        ("M_A y 1 mrad", "M_A", bs.Y, 1.0),
        ("M_A y 20 mrad", "M_A", bs.Y, 20.0),
        ("BS2 z 1 mrad", "BS2", bs.Z, 1.0),
        ("BS2 x 5 mrad", "BS2", bs.X, 5.0),
    )
    with common.cpu_slots(1), offset_grid(*offset):
        for tag, part, axis, mrad in cases:
            scene = tilted(base, part, axis, mrad)
            det = scene.detectors[0]
            config = JobConfig(field_n=128, det_n=128, m=(5, 3), promote=False)
            try:
                twin = accel.straight_path(arm_path(scene, scene.arms_at(det.id)[0]))
                straight = run_scene(scene, replace(config, surface_model="straight"))
                ray = run_scene(scene, replace(config, surface_model="ray"))
            except Exception as ex:  # a refusal is a result here
                out[tag] = {"refused": f"{type(ex).__name__}: {ex}"}
                print(tag, out[tag], flush=True)
                continue
            reference = led_reference(scene, 128, emitters_of(straight, scene, offset))
            row = {
                "straightened": twin is not None,
                "straight_vs_reference": compare(straight, reference),
                "ray_vs_reference": compare(ray, reference),
                "straight_vs_ray": compare_jobs(straight, ray),
                "warnings_straight": dict(straight.warnings),
                "warnings_ray": dict(ray.warnings),
            }
            out[tag] = row
            print(tag, json.dumps(row), flush=True)
    return out


def run_refuse() -> dict[str, object]:
    """Which arms of the plan's scenes straighten, at the walk the job passes (S/2) and at the walk at each part."""
    rows = {}
    scenes = {
        "S-S": bs.s_s(132.5),
        "S-S far": bs.s_s(2199.5, far=True),
        "S-T": bs.s_t(2.0) if hasattr(bs, "s_t") else None,
        "S-TS": bs.s_ts(133.0),
        "S-EV": bs.s_ev(),
        "S-W": bs.s_w(),
        "S-EV-lowtilt": bs.s_ev_lowtilt(),
        "S-W-lowtilt": bs.s_w_lowtilt(),
        "S-LI": bs.s_li(),
    }
    for name, scene in scenes.items():
        if scene is None:
            continue
        scene = resolved(scene)
        walk = bs.beam_shift_mm(scene) / 2.0
        arms = []
        for arm in scene.arms_at(scene.detectors[0].id):
            path = arm_path(scene, arm, BenchOptions())
            if isinstance(path, BridgeRejected):
                arms.append({"rejected": path.code})
                continue
            twin = accel.straight_path(path, walk)
            extents = [
                {
                    "part": row.part if hasattr(row, "part") else None,
                    "r": row.r_mm,
                    "h": row.h_mm,
                    "theta": row.theta_deg,
                    "w": row.w_mm,
                    "added": row.added,
                    "clear_w": (row.r_mm - row.h_mm - walk) * math.cos(math.radians(row.theta_deg)) / row.w_mm,
                }
                for row in path.extents
            ]
            arms.append(
                {
                    "straight": twin is not None,
                    "at_zero_walk": accel.straight_path(path, 0.0) is not None,
                    "roles": sorted({o.role for o in path.origin}),
                    "mirrors": sum(1 for o in path.origin if o.role == "mirror"),
                    "extents": extents,
                }
            )
        rows[name] = {"walk_mm": walk, "arms": arms}
        print(name, json.dumps(rows[name]), flush=True)
    return rows


def laser_lens_scene(
    tilt_deg: float = 0.0,
    tilt_axis: tuple[float, float, float] = bs.X,
    decentre_mm: float = 0.0,
    mirror_mrad: float = 0.0,
    half: float = 0.4,
) -> bs.Scene:
    """Laser w0 = 1 mm along +z, a 45 degree mirror to +y, an ideal lens f = 100 at 50 mm, a detector 100 mm behind
    it."""
    normal = bs._rotated(bs._unit(0.0, 1.0, -1.0), bs.X, mirror_mrad * 1e-3)
    lens_normal = bs._rotated(bs.Y, tilt_axis, math.radians(tilt_deg))
    return bs.Scene(
        "lens-behind-mirror",
        {"tilt_deg": tilt_deg, "decentre_mm": decentre_mm, "mirror_mrad": mirror_mrad},
        (
            bs.Part("M", "mirror", (0.0, 0.0, 0.0), normal, 15.0),
            bs.Part("L", "lens_ideal", (decentre_mm, 50.0, 0.0), lens_normal, 15.0, {"f_mm": 100.0}),
        ),
        bs.Source("laser", (0.0, 0.0, -50.0), bs.Z, bs.X, bs.HENE_UM, 1.0),
        (bs.Detector("D", (0.0, 150.0, 0.0), (0.0, -1.0, 0.0), bs.X, half, 256),),
        256,
        (bs._arm("M:R", "L:P", "D"),),
        ("centroid",),
    )


def spot(i: np.ndarray, half: float) -> dict[str, float]:
    n = i.shape[0]
    axis = ref.det_axis(n, half)
    pu, pv = i.sum(axis=0) / i.sum(), i.sum(axis=1) / i.sum()
    mu, mv = float(pu @ axis), float(pv @ axis)
    return {
        "cu_mm": mu,
        "cv_mm": mv,
        "wu_um": 2e3 * math.sqrt(float(pu @ (axis - mu) ** 2)),
        "wv_um": 2e3 * math.sqrt(float(pv @ (axis - mv) ** 2)),
    }


def run_lens() -> dict[str, object]:
    """An ideal lens behind a mirror with h != 0 or theta != 0. `straight_path` puts every lens on the axis, normal
    to the
    chief. v1.1's lens refuses this path (paraxial_oblique), so it needs p0-e1g's patch, which M1 owns: the folded job
    with the patch is the truth here, plus thin-lens geometry for where the spot must land."""
    from proto import paraxial_patch

    paraxial_patch.install()
    plain_options = fj.BenchOptions

    def patched(**kwargs) -> BenchOptions:
        return plain_options(allow_oblique_paraxial=True, **kwargs)

    fj.BenchOptions = patched
    out: dict[str, object] = {}
    cases = (
        ("on axis (control)", {}),
        ("lens decentred 0.2 mm", {"decentre_mm": 0.2}),
        ("mirror tilted 1 mrad before the lens", {"mirror_mrad": 1.0}),
        ("mirror tilted 5 mrad before the lens", {"mirror_mrad": 5.0}),
        ("lens tilted 5 deg in plane", {"tilt_deg": 5.0, "tilt_axis": bs.Z}),
        ("lens tilted 10 deg in plane", {"tilt_deg": 10.0, "tilt_axis": bs.Z}),
        ("lens tilted 10 deg other axis", {"tilt_deg": 10.0, "tilt_axis": bs.X}),
        ("lens tilted 20 deg in plane", {"tilt_deg": 20.0, "tilt_axis": bs.Z}),
    )
    try:
        for name, kwargs in cases:
            half = (
                1.3 if kwargs.get("mirror_mrad", 0.0) >= 5.0 else (0.8 if kwargs.get("tilt_deg", 0.0) >= 10.0 else 0.4)
            )
            scene = laser_lens_scene(half=half, **kwargs)
            path = arm_path(scene, scene.arms[0], BenchOptions(allow_oblique_paraxial=True))
            if isinstance(path, BridgeRejected):
                out[name] = {"rejected": path.code, "reason": path.reason}
                continue
            twin = accel.straight_path(path)
            config = JobConfig(field_n=256, det_n=256, promote=False)
            ray = run_scene(scene, replace(config, surface_model="ray"))
            row: dict[str, object] = {
                "straightened": twin is not None,
                "ray": spot(ray.arm_intensity[0], half),
                "ray_warnings": dict(ray.warnings),
            }
            if twin is not None:
                folded = run_scene(scene, replace(config, surface_model="straight"))
                row["straight"] = spot(folded.arm_intensity[0], half)
                row["straight_warnings"] = dict(folded.warnings)
                row["straight_vs_ray_rel_l2"] = rel_l2(folded.arm_intensity[0], ray.arm_intensity[0])
            out[name] = row
            print(name, json.dumps(row), flush=True)
    finally:
        fj.BenchOptions = plain_options
    return out


def folding_scene(a: float = 0.05, height: float = 20.0, half: float = 8.0, n: int = 128) -> bs.Scene:
    """S-S with a K-mirror on the B arm's last leg: three more reflections that keep the axis and invert z. Arm A has 2
    mirrors, arm B 5: a wavefront-folding interferometer, where the arms' parities differ and each emitter's two beams
    tilt apart. V then depends on the pixel. The plan's paths all have equal parity in both arms, so this is new ground
    for `flips % 2`, for the rule's u (the slope at the lit pixel, not at the centre) and for L5's J."""
    base = bs.s_s(0.0)
    length = 100.0
    s = math.sqrt(0.5)
    n1 = bs._unit(1.0 - s, 0.0, -s)
    n3 = bs._unit(s - 1.0, 0.0, -s)
    x1 = 30.0
    k = (
        bs.Part("K1", "mirror", (x1, length, 0.0), n1, 40.0),
        bs.Part("K2", "mirror", (x1 + height, length, height), bs.Z, 40.0),
        bs.Part("K3", "mirror", (x1 + 2.0 * height, length, 0.0), n3, 40.0),
    )
    arms = (
        bs._arm("COL:P", "BS1:T", "M_A:R", "BS2:R", "D1"),
        bs._arm("COL:P", "BS1:R", "M_B:R", "K1:R", "K2:R", "K3:R", "BS2:T", "D1"),
    )
    return replace(
        base,
        name="S-S-folding",
        parts=(*base.parts, *k),
        source=replace(base.source, emitter_mm=(a, a)),
        detectors=tuple(replace(det, half_width_mm=half, n_px=n) for det in base.detectors),
        arms=arms,
        field_n=128,
    )


def run_folding() -> dict[str, object]:
    out: dict[str, object] = {}
    offset = (0.01, 0.015)
    with common.cpu_slots(1):
        scene = folding_scene()
        with offset_grid(*offset):
            config = JobConfig(field_n=128, det_n=128, promote=False)
            straight = run_scene(scene, replace(config, surface_model="straight"))
            m = straight.m
            ray = run_scene(scene, replace(config, surface_model="ray", m=m))
            points = emitters_of(straight, scene, offset)
            reference = led_reference(scene, 128, points)
            rows: dict[str, object] = {
                "m": list(m),
                "u_x": straight.rule.rule_x.u,
                "u_y": straight.rule.rule_y.u,
                "n_mirrors": [len(Unfolded(scene, a).mirrors) for a in scene.arms_at(scene.detectors[0].id)],
                "straight_vs_reference_same_points": compare(straight, reference),
                "ray_vs_reference_same_points": compare(ray, reference),
                "straight_vs_ray": compare_jobs(straight, ray),
                "warnings": dict(straight.warnings),
            }
            with no_flip():
                planted = run_scene(scene, replace(config, surface_model="straight", m=m))
            rows["planted_no_flip_vs_reference"] = compare(planted, reference)
            # The rule's quadrature on this V(P): the same job against a dense direct sum.
            dx, dy = scene.source.emitter_mm
            xx, yy = np.meshgrid(ref.midpoints(dx, 2 * m[0] + 1, offset[0]), ref.midpoints(dy, 4 * m[1] + 1, offset[1]))
            dense = led_reference(scene, 128, np.stack([xx.ravel(), yy.ravel()], axis=1))
            total = dense["ia"] + dense["ib"]
            i_ref = total + 2.0 * dense["mutual"].real
            lit = i_ref >= 0.1 * float(i_ref.max())
            v_ref = 2.0 * np.abs(dense["mutual"]) / total
            v_job = 2.0 * np.abs(straight.mutual[(0, 1)]) / (straight.arm_intensity[0] + straight.arm_intensity[1])
            usage = np.abs(v_job - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
            rows["pixel_v_usage_vs_dense"] = float(usage[lit].max())
            rows["v_ref_range_lit"] = [float(v_ref[lit].min()), float(v_ref[lit].max())]
            rows["i_rel_l2_vs_dense"] = rel_l2(straight.intensity, i_ref)
        out["folding"] = rows
        print(json.dumps(rows), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("parity", "mirrors", "tilt", "refuse", "lens", "folding"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    start = time.perf_counter()
    result = {
        "folding": run_folding,
        "parity": run_parity,
        "mirrors": run_mirrors,
        "tilt": run_tilt,
        "refuse": run_refuse,
        "lens": run_lens,
    }[args.what]()
    result["wall_s"] = time.perf_counter() - start
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
