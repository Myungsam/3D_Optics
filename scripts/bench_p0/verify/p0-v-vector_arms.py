"""p0-v-vector: odd and non-planar arms in a real job, against each emitter's chief carried through the arm's isometry.

E7 ran an odd difference of reflections at chain level only, and non-planar arms only where the U-turn undoes itself.
Here a job runs on (2, 3) arms and on a periscope that turns the frame, with a point emitter and with an extended one,
whose tilt the two arms now carry differently (reversal and rotation shear). The reference knows no frames: each arm is
the product of its reflections applied to the lens point and the direction, in bench coordinates. Never official.

    uv run python scripts/bench_p0/verify/p0-v-vector_arms.py        # odd and non-planar arms, point and extended
    uv run python scripts/bench_p0/verify/p0-v-vector_arms.py three  # three arms, plan line 300 written out
    uv run python scripts/bench_p0/verify/p0-v-vector_arms.py laser  # a laser, a tilted mirror: the route that is left
    uv run python scripts/bench_p0/verify/p0-v-vector_arms.py zero   # where the cap zeroes the interference term
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto import vector_field as vf  # noqa: E402
from proto.fringe_job import JobConfig  # noqa: E402
from proto.vector_field import VectorSource  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_job", Path(__file__).with_name("p0-v-vector_job.py"))
job = importlib.util.module_from_spec(_spec)
sys.modules["v_job"] = job
_spec.loader.exec_module(job)
ref = job.ref
my_chain = job.my_chain

SQ = math.sqrt(0.5)
LAM = 0.53e-3


def show(obj) -> None:
    print(
        json.dumps(obj, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    )


def arm_isometry(scene: bs.Scene, arm: bs.Arm) -> tuple[np.ndarray, np.ndarray]:
    """``p -> R p + t``, the product of the arm's reflections in bench coordinates."""
    r = np.eye(3)
    t = np.zeros(3)
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            part = scene.part(part_id)
            n = ref.unit(part.normal)
            c = np.asarray(part.position, dtype=float)
            m = np.eye(3) - 2.0 * np.outer(n, n)
            r, t = m @ r, m @ (t - c) + c
    return r, t


def arm_amplitude(scene: bs.Scene, arm: bs.Arm) -> complex:
    """Plan §3.3: an ideal splitter's ``r = i sqrt(R)``, ``t = sqrt(T)``, multiplied along the arm."""
    amp = 1.0 + 0.0j
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        part = scene.part(part_id)
        if part.kind == "splitter":
            big_r = float(part.params["R"])
            amp *= 1j * math.sqrt(big_r) if event == "R" else math.sqrt(1.0 - big_r)
    return amp


def detector_points(scene: bs.Scene, det) -> np.ndarray:
    d = scene.detector
    u = np.asarray(d.u_axis, dtype=float)
    v = np.cross(np.asarray(d.normal, dtype=float), u)
    uu, vv = det.axes_xy()
    gu, gv = np.meshgrid(uu, vv)
    return np.asarray(d.position, dtype=float) + gu[..., None] * u + gv[..., None] * v


def emitter_u(scene, iso, points, xe, ye, w=2.0, lam=LAM) -> np.ndarray:
    """One emitter, one arm, at the detector's points: chief through the lens point, parallel Gaussian, Siegman signs"""
    src = scene.source
    d0 = np.asarray(src.direction, dtype=float)
    x0 = np.asarray(src.x_axis, dtype=float)
    y0 = np.cross(d0, x0)
    lens = np.asarray(scene.part("COL").position, dtype=float)
    s = np.asarray(src.position, dtype=float)
    k = 2.0 * math.pi / lam
    de = ref.unit(lens - (s + xe * x0 + ye * y0))
    start = lens + xe * x0 + ye * y0
    r_, t_ = iso
    start_img = r_ @ start + t_
    lens_img = r_ @ lens + t_
    de_img = r_ @ de
    rel = points - start_img
    along = rel @ de_img
    rho2 = np.sum(rel * rel, axis=-1) - along**2
    zr = math.pi * w**2 / lam
    q = along + 1j * zr
    env = (1j * zr / q) * np.exp(-1j * k * rho2 / (2.0 * q))
    # the plane wave's phase from the lens centre: a shift of the lens point along the beam is not an OPL
    return env * np.exp(-1j * k * ((points - lens_img) @ de_img))


def moments(scene, points, n_ex: int, n_ey: int) -> dict:
    arms = scene.arms_at(scene.detector.id)
    isos = [arm_isometry(scene, arm) for arm in arms]
    amp = [arm_amplitude(scene, arm) for arm in arms]
    a_x, a_y = scene.source.emitter_mm or (0.0, 0.0)
    ex = (np.arange(n_ex) - n_ex / 2 + 0.5) * (a_x / n_ex) if a_x > 0 else np.array([0.0])
    ey = (np.arange(n_ey) - n_ey / 2 + 0.5) * (a_y / n_ey) if a_y > 0 else np.array([0.0])
    ia, ib, m = 0.0, 0.0, 0.0
    for xe in ex:
        for ye in ey:
            ua = amp[0] * emitter_u(scene, isos[0], points, xe, ye)
            ub = amp[1] * emitter_u(scene, isos[1], points, xe, ye)
            ia = ia + np.abs(ua) ** 2
            ib = ib + np.abs(ub) ** 2
            m = m + ua * np.conj(ub)
    n = ex.size * ey.size
    return {"ia": ia / n, "ib": ib / n, "m": m / n}


def periscope_scene(emitter=(0.0, 0.0), *, half: float = 8.0, n_det: int = 128) -> bs.Scene:
    """Arm A: BS1:T, then +x -> +z -> +y -> -z -> +x by four mirrors, back on arm B's final line, which is out of the
    plane and back: the frame comes out turned. Arm B: BS1:R, M_B. (4, 2) reflections at D1."""
    n = ref.unit((1.0, -1.0, 0.0))
    x, y, z = np.eye(3)
    parts = (
        bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
        bs.Part("BS1", "splitter", (0.0, 0.0, 0.0), tuple(n), 19.0, {"R": 0.5}),
        bs.Part("P1", "mirror", (30.0, 0.0, 0.0), tuple(ref.unit(x - z)), 19.0),
        bs.Part("P2", "mirror", (30.0, 0.0, 40.0), tuple(ref.unit(z - y)), 19.0),
        bs.Part("P3", "mirror", (30.0, 100.0, 40.0), tuple(ref.unit(y + z)), 19.0),
        bs.Part("P4", "mirror", (30.0, 100.0, 0.0), tuple(ref.unit(-z - x)), 19.0),
        bs.Part("M_B", "mirror", (0.0, 100.0, 0.0), tuple(n), 19.0),
    )
    source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=emitter, theta_rad=0.02)
    det = bs.Detector("D1", (150.0, 100.0, 0.0), (-1.0, 0.0, 0.0), bs.Y, half, n_det)
    arms = (
        bs._arm("COL:P", "BS1:T", "P1:R", "P2:R", "P3:R", "P4:R", "D1"),
        bs._arm("COL:P", "BS1:R", "M_B:R", "D1"),
    )
    return bs.Scene("PERI", {}, parts, source, (det,), 128, arms, ("mutual",))


def twisted_scene(emitter=(0.0, 0.0), *, half: float = 8.0, n_det: int = 128) -> bs.Scene:
    """Arm A, three non-coplanar mirrors: +x -> +z -> +y -> +x, the product swaps bench y and z. Arm B, four mirrors
    that undo each other: +x -> +y -> +z -> +y -> +x. One line at the end, equal paths: (3, 4) reflections, not planar.
    So x alone meets an orthogonal arm (V = 0 with no element in it), and 45° gives V = 1 with the sign turned."""
    x, y, z = np.eye(3)
    parts = (
        bs.Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), bs.X, 19.0, {"f_mm": 100.0}),
        bs.Part("BS1", "splitter", (0.0, 0.0, 0.0), tuple(ref.unit((1.0, -1.0, 0.0))), 19.0, {"R": 0.5}),
        bs.Part("R1", "mirror", (30.0, 0.0, 0.0), tuple(ref.unit(x - z)), 19.0),
        bs.Part("R2", "mirror", (30.0, 0.0, 40.0), tuple(ref.unit(z - y)), 19.0),
        bs.Part("R3", "mirror", (30.0, 100.0, 40.0), tuple(ref.unit(y - x)), 19.0),
        bs.Part("M1", "mirror", (0.0, 30.0, 0.0), tuple(ref.unit(y - z)), 19.0),
        bs.Part("M2", "mirror", (0.0, 30.0, 40.0), tuple(ref.unit(z - y)), 19.0),
        bs.Part("M3", "mirror", (0.0, 100.0, 40.0), tuple(ref.unit(y - x)), 19.0),
    )
    source = bs.Source("led", (-150.0, 0.0, 0.0), bs.X, bs.Y, 0.53, 2.0, 0.0, emitter_mm=emitter, theta_rad=0.02)
    det = bs.Detector("D1", (150.0, 100.0, 40.0), (-1.0, 0.0, 0.0), bs.Y, half, n_det)
    arms = (
        bs._arm("COL:P", "BS1:T", "R1:R", "R2:R", "R3:R", "D1"),
        bs._arm("COL:P", "BS1:R", "M1:R", "M2:R", "M3:R", "D1"),
    )
    return bs.Scene("TWIST", {}, parts, source, (det,), 128, arms, ("mutual",))


def run_case(title: str, scene: bs.Scene, model: str, n_ex: int, n_ey: int) -> dict:
    arms = scene.arms_at(scene.detector.id)
    isos = [arm_isometry(scene, a) for a in arms]
    d0 = np.asarray(scene.source.direction, dtype=float)
    row: dict = {
        "title": title,
        "model": model,
        "reflections": [vf.arm_jones(scene, a).reflections for a in arms],
        "final_directions": [(iso[0] @ d0).round(9).tolist() for iso in isos],
    }
    config = JobConfig(field_n=128, det_n=128, surface_model=model, promote=False)
    try:
        scalar = fj.run_scene(scene, config)
    except Exception as e:  # noqa: BLE001 - a refusal is a result
        row["error"] = repr(e)[:300]
        return row
    row["m"] = list(scalar.m)
    row["rejected"] = [list(r) for r in scalar.rejected]
    row["defects"] = list(scalar.defects)
    if len(scalar.arm_intensity) < 2:
        return row
    pts = detector_points(scene, scalar.det)
    mom = moments(scene, pts, n_ex, n_ey)
    s = float(np.sum(scalar.arm_intensity[0] * mom["ia"]) / np.sum(mom["ia"] ** 2))
    row["scale"] = s
    row["arm_a_rel_l2"] = mt.rel_l2(scalar.arm_intensity[0], s * mom["ia"])
    row["arm_b_rel_l2"] = mt.rel_l2(scalar.arm_intensity[1], s * mom["ib"])
    row["mutual_complex_rel_l2"] = mt.rel_l2(scalar.mutual[(0, 1)], s * mom["m"])
    row["mutual_complex_rel_l2_conj_planted"] = mt.rel_l2(np.conj(scalar.mutual[(0, 1)]), s * mom["m"])
    row["V_mutual_job"] = mt.v_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity)
    row["V_mutual_ref"] = mt.v_mutual(mom["m"], mom["ia"], mom["ib"])
    lit = (mom["ia"] + mom["ib"]) >= 0.1 * float((mom["ia"] + mom["ib"]).max())
    vmap_job = mt.v_map_from_mutual(scalar.mutual[(0, 1)], *scalar.arm_intensity)
    vmap_ref = mt.v_map_from_mutual(mom["m"], mom["ia"], mom["ib"])
    row["V_pixel_max_abs_err_on_lit"] = float(np.max(np.abs(vmap_job - vmap_ref)[lit]))
    row["V_pixel_max_ref_on_lit"] = float(np.max(vmap_ref[lit]))
    row["states"] = {}
    for label, state in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("45", (SQ, SQ)), ("cir", (SQ, 1j * SQ))):
        st = np.asarray(state, dtype=complex)
        ea, eb = my_chain(scene, arms[0], [], st), my_chain(scene, arms[1], [], st)
        ov = complex(np.vdot(eb, ea))
        out = vf.with_output_jones(scalar, scene, VectorSource(jx=state[0], jy=state[1]))
        i_ref = s * (mom["ia"] + mom["ib"] + 2.0 * np.real(ov * mom["m"]))
        row["states"][label] = {
            "my_overlap": [ov.real, ov.imag],
            "their_overlap": [
                complex(np.vdot(vf.arm_jones(scene, arms[1]).vector(st), vf.arm_jones(scene, arms[0]).vector(st))).real,
                complex(np.vdot(vf.arm_jones(scene, arms[1]).vector(st), vf.arm_jones(scene, arms[0]).vector(st))).imag,
            ],
            "V_job": mt.v_mutual(out.mutual[(0, 1)], *out.arm_intensity),
            "I_rel_l2_ref": mt.rel_l2(out.intensity, i_ref),
            "I_rel_l2_scalar": mt.rel_l2(out.intensity, scalar.intensity),
        }
    return row


def three_arms() -> dict:
    """Three arms on one detector, one of them odd: ``I = sum_c |sum_a p_a,c U_a|^2`` written out against the job."""
    base = job.odd_scene()
    a = ("COL:P", "BS1:T", "M_A:R", "BS2:R", "D1")
    b = ("COL:P", "BS1:R", "M_B:R", "BS2:T", "D1")
    c = ("COL:P", "BS1:R", "F1:R", "F2:R", "BS2:T", "D1")
    m_b = bs.Part("M_B", "mirror", (0.0, 100.0, 0.0), tuple(ref.unit((1.0, -1.0, 0.0))), 19.0)
    scene = replace(
        base, parts=(*base.parts, m_b), arms=(bs._arm(*a), bs._arm(*b), bs._arm(*c)), detectors=base.detectors
    )
    config = JobConfig(field_n=128, det_n=128, surface_model="ray", promote=False)
    rows = []
    scalar = fj.run_scene(scene, config)
    arms = scene.arms_at("D1")
    pts = detector_points(scene, scalar.det)
    fields = [arm_amplitude(scene, arm) * emitter_u(scene, arm_isometry(scene, arm), pts, 0.0, 0.0) for arm in arms]
    s = float(np.sum(scalar.arm_intensity[0] * np.abs(fields[0]) ** 2) / np.sum(np.abs(fields[0]) ** 4))
    for label, state in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("45", (SQ, SQ)), ("cir", (SQ, 1j * SQ))):
        st = np.asarray(state, dtype=complex)
        vectors = [my_chain(scene, arm, [], st) for arm in arms]
        total = sum(vectors[k][..., None, None] * fields[k] for k in range(3))
        mine = s * np.sum(np.abs(total) ** 2, axis=0)
        got = vf.run_vector_scene(scene, config, VectorSource(jx=state[0], jy=state[1]))
        planted = sum(np.abs(np.array([1.0]))[..., None, None] * fields[k] for k in range(3))
        rows.append(
            {
                "state": label,
                "pairs": sorted(str(k) for k in got.mutual),
                "I_rel_l2_mine": mt.rel_l2(got.intensity, mine),
                "I_rel_l2_mine_if_scalar": mt.rel_l2(s * np.sum(np.abs(planted) ** 2, axis=0), mine),
            }
        )
    return {"rows": rows, "arms": [list(arm.signature) for arm in arms]}


def laser() -> dict:
    """``s_mz_l``: a tilted M_B and real fringes. In-plane x reads cos 2α against the conductor; two replays refuse."""
    out: dict = {"rows": []}
    for alpha in (1.0, 2.0):
        scene = bs.s_mz_l(alpha)
        config = JobConfig(field_n=128, det_n=128, surface_model="ray", promote=False)
        scalar = fj.run_scene(scene, config)
        arms = scene.arms_at(scene.detector.id)
        for label, state in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("45", (SQ, SQ))):
            st = np.asarray(state, dtype=complex)
            ov = complex(np.vdot(my_chain(scene, arms[1], [], st), my_chain(scene, arms[0], [], st)))
            got = vf.with_output_jones(scalar, scene, VectorSource(jx=state[0], jy=state[1]))
            i_ref = sum(scalar.arm_intensity) + 2.0 * np.real(ov * scalar.mutual[(0, 1)])
            out["rows"].append(
                {
                    "alpha_mrad": alpha,
                    "state": label,
                    "my_overlap": [ov.real, ov.imag],
                    "cos_2alpha": math.cos(2e-3 * alpha),
                    "I_rel_l2_mine": mt.rel_l2(got.intensity, i_ref),
                    "I_rel_l2_scalar": mt.rel_l2(got.intensity, scalar.intensity),
                }
            )
    scene = bs.s_mz_l(1.0)
    config = JobConfig(field_n=128, det_n=128, surface_model="ray", promote=False)
    try:
        vf.run_vector_scene(scene, config, VectorSource(jx=SQ, jy=SQ, y_field="same"))
        out["two_on_laser"] = "ran"
    except ValueError as e:
        out["two_on_laser"] = f"refused: {e}"
    return out


def arms_table() -> dict:
    odd = job.odd_scene
    rows = []
    for title, scene, nx, ny in (
        ("control: S-S u=0.5", bs.s_s(132.5), 100, 20),
        ("odd (2,3), point", odd(), 1, 1),
        ("odd (2,3), 0.02 x 0.02 mm", odd(emitter=(0.02, 0.02)), 60, 10),
        ("odd (2,3), 0.2 x 0.2 mm", odd(emitter=(0.2, 0.2)), 200, 20),
        ("periscope (4,2), point", periscope_scene(), 1, 1),
        ("periscope (4,2), 0.02 x 0.02 mm", periscope_scene(emitter=(0.02, 0.02)), 40, 40),
        ("periscope (4,2), 0.2 x 0.2 mm", periscope_scene(emitter=(0.2, 0.2)), 100, 40),
        ("twist (3,4), point", twisted_scene(), 1, 1),
        ("twist (3,4), 0.02 x 0.02 mm", twisted_scene(emitter=(0.02, 0.02)), 40, 40),
        ("twist (3,4), 0.2 x 0.2 mm", twisted_scene(emitter=(0.2, 0.2)), 100, 40),
    ):
        for model in ("ray",) if "control" not in title else ("straight",):
            rows.append(run_case(title, scene, model, nx, ny))
            print(title, model, flush=True)
    return {"rows": rows}


def _ridge(sinc_scale: float, *, squared: bool = False, w: float = 2.0) -> float:
    """``int exp(-2 s^2 / w^2) f(s) ds / int exp(-2 s^2 / w^2) ds`` with ``f = sinc(sinc_scale s)``, or its square."""
    s = np.linspace(-12.0 * w, 12.0 * w, 400001)
    g = np.exp(-2.0 * s**2 / w**2)
    f = np.sinc(sinc_scale * s)
    return float(np.sum(g * (f * f if squared else f)) / np.sum(g))


def zero_rule() -> dict:
    """``sampling.emitter_grid`` zeroes the interference term past the cap on the word that the true V is below the
    tolerance there. That holds for a uniform shear. Under image reversal or rotation the shear goes to 0 on a line or a
    point: V is 1 there, and the area V may be well above the tolerance. Plans only: a zeroed job's mutual is 0 by
    construction, so running it would add nothing. The V here is closed form, with the walk of the beam left out:

    - one axis reversed (odd arms): ``sinc(2 a y / (lam f))`` over the beam;
    - both axes reversed (a half turn, the periscope): the square of that;
    - axes swapped (the twist): ``sinc^2(a (y - z) / (lam f))``, a ridge along y = z.

    This file's table has the same V by the emitter sum at the sizes that job can reach: 0.05286, 0.002794, 0.07304."""
    lam_f = 0.53e-3 * 100.0
    rows = []
    frames = (
        ("control: S-S far, u = 41.5, translation shear", bs.s_s(2199.5, far=True), 512, None),
        ("odd (2,3), 0.2 mm", job.odd_scene(emitter=(0.2, 0.2)), 128, _ridge(2.0 * 0.2 / lam_f)),
        ("odd (2,3), 0.5 mm", job.odd_scene(emitter=(0.5, 0.5), half=9.5), 256, _ridge(2.0 * 0.5 / lam_f)),
        ("odd (2,3), 1 mm", job.odd_scene(emitter=(1.0, 1.0), half=9.5, field_n=512), 512, _ridge(2.0 / lam_f)),
        ("periscope (4,2), 0.2 mm", periscope_scene(emitter=(0.2, 0.2)), 128, _ridge(2.0 * 0.2 / lam_f) ** 2),
        (
            "twist (3,4), 0.05 mm",
            twisted_scene(emitter=(0.05, 0.05)),
            128,
            _ridge(math.sqrt(2.0) * 0.05 / lam_f, squared=True),
        ),
        (
            "twist (3,4), 0.1 mm",
            twisted_scene(emitter=(0.1, 0.1)),
            128,
            _ridge(math.sqrt(2.0) * 0.1 / lam_f, squared=True),
        ),
        (
            "twist (3,4), 0.2 mm",
            twisted_scene(emitter=(0.2, 0.2)),
            128,
            _ridge(math.sqrt(2.0) * 0.2 / lam_f, squared=True),
        ),
    )
    for title, scene, field_n, closed in frames:
        config = JobConfig(field_n=field_n, det_n=128, surface_model="straight" if "S-S" in title else "ray")
        plan = fj.plan_job(scene, config)
        row = {
            "title": title,
            "zero_mutual": plan.zero_mutual,
            "m": list(plan.m),
            "m_required": [plan.rule.rule_x.m_required, plan.rule.rule_y.m_required],
            "u": [plan.rule.rule_x.u, plan.rule.rule_y.u],
            "warnings": dict(plan.warnings),
            "V_closed_form": closed,
            "tolerance": None if closed is None else 0.02 * max(closed, 0.2),
            "over_tolerance_if_zeroed": None if closed is None else closed > 0.02 * max(closed, 0.2),
        }
        rows.append(row)
    return {"rows": rows, "sinc_checks": {"a = 0.2, one axis": _ridge(2.0 * 0.2 / lam_f)}}


CHECKS = {"table": arms_table, "three": three_arms, "laser": laser, "zero": zero_rule}


def main() -> int:
    for name in sys.argv[1:] or ["table"]:
        with common.cpu_slots(1):
            print(f"=== {name}", flush=True)
            show(CHECKS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
