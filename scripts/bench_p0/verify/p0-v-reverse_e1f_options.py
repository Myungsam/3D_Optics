"""E1f option 2, measured: the bridge unfolds flat mirrors (verifier p0-v-reverse; E1f note "선택지", plan line 402).

E1f left option 2 unmeasured. Its text says: compute on the unfolded file, then restore the frame and flip the rows.
This
script builds that from a folded ``LensSystem`` with no input from E1f's ``unfolded_path``: every surface's frame is
taken
to its image through all the flat mirrors before it, and the surface is rewritten for the right-handed image frame.

For a surface with axes (x, y, z), mirror product M, and the chief crossing along +z or -z of it:
    X = M x, Z = +-M z so that Z runs along the unfolded chief, Y = Z x X.
    Local coordinates go (x, y, z) -> (x, sy*y, sz*z), sy = Y.(M y), sz = Z.(M z).
    So curvature and aspheric terms take sz, a decentred aperture's dy takes sy. Every kind v1.1 accepts is even in y
    about its local axes, so nothing else changes. A COORDBRK is dropped, its effect is in the frames.

Parity is tested where a round beam cannot hide it: a 45-degree cylinder (TOROIDAL, ``cyl45.zmx``) and a decentred
aperture
after one, two and three fold mirrors, and a decentred tilted lens. Two controls. ``rel_l2_wrong_flip`` is the other row
order, and for the cylinder it is also the image a verbatim +45 degree copy of the file would give after an odd product.
``rel_l2_naive`` copies the part as a rigid body: it only bites on the decentred aperture (its dy keeps its sign),
because
the entry frame already holds the cylinder's rotation; in the tilted-lens scene it moves the detector, so it says
nothing.

The folded file through v1.1 is the comparison in the safe region (no aberrated focus near a mirror, E1f's row passes
there). The closed-form sign of <xy> behind a 45-degree cylinder is the reference that owes nothing to the pipeline.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_options.py`` (wrap in one slot; about 2 minutes).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto.bridge import (  # noqa: E402
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    ZmxSpan,
    build_path_system,
    frame_at,
)

K = importlib.import_module("p0-v-reverse_refkit")
S = importlib.import_module("p0-v-reverse_scene")

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.contracts.source_imaging_types import LaserSource  # noqa: E402
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.contracts.zmx_types import Aperture, Decenter, build_system, make_surface  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.trace.tracer import trace  # noqa: E402
from optray.wave.pipeline import WavePipeline  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

OFF = BenchOptions(extent_apertures=False)
WL = 0.6328
ZMX = common.ZMX_DIR


def euler_xyz_deg(r: np.ndarray) -> tuple[float, float, float]:
    """(tx, ty, tz) of ``R = Rx(tx) Ry(ty) Rz(tz)``, the order 0 tilt of frames.decenter_transform."""
    b = math.asin(max(-1.0, min(1.0, float(r[0, 2]))))
    a = math.atan2(-float(r[1, 2]), float(r[2, 2]))
    c = math.atan2(-float(r[0, 1]), float(r[0, 0]))
    return math.degrees(a), math.degrees(b), math.degrees(c)


def chief_of(system, source):
    rays = RayBundle(np.array([[0.0, 0.0, min(source.waist_s_mm, -10.0)]]), np.array([[0.0, 0.0, 1.0]]), WL)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))
    return trace(free, rays, S.GLASS)


def reflection(point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    n = normal / np.linalg.norm(normal)
    m = np.eye(4)
    m[:3, :3] = np.eye(3) - 2.0 * np.outer(n, n)
    m[:3, 3] = 2.0 * float(point @ n) * n
    return m


def scaled(s, sz: float, sy: float):
    """The surface in coordinates (x, sy*y, sz*z)."""
    parm = s.parm
    if s.kind in ("EVENASPH", "ODDASPHE"):
        parm = tuple((i, sz * v) for i, v in s.parm)
    elif s.kind == "TOROIDAL":
        parm = tuple((i, v if i == 1 else sz * v) for i, v in s.parm)
    ap = tuple(replace(a, dy=sy * a.dy) for a in s.apertures)
    return replace(s, curv=sz * s.curv, parm=parm, apertures=ap)


def unfold(system, source, *, rigid_part_from: int | None = None):
    """The unfolded ``LensSystem`` of ``system`` (module docstring). ``rigid_part_from``: the naive variant, surfaces
    from that index on keep the file's relative frames and parameters, only the first one is imaged."""
    frames = [np.asarray(f.matrix, dtype=np.float64) for f in surface_frames(system)]
    chief = chief_of(system, source)
    if not bool(chief.valid[0]):
        raise ValueError("chief fails")
    dirs = chief.dir[:, 0]
    surfaces = system.surfaces
    m = np.eye(4)
    n_mirror = 0
    templates, placed = [], []
    entry_old, entry_new = None, None
    for k in range(1, len(surfaces)):
        s = surfaces[k]
        if s.kind == "COORDBRK":
            continue
        if s.is_mirror:
            if s.curv != 0.0:
                raise ValueError("only flat mirrors unfold")
            m = m @ reflection(frames[k][:3, 3], frames[k][:3, 2])
            n_mirror += 1
            continue
        f = frames[k]
        mm = m[:3, :3]
        trav = 1.0 if float(dirs[k - 1] @ f[:3, 2]) > 0.0 else -1.0
        z_img = mm @ f[:3, 2]
        z_new = trav * z_img
        x_new = mm @ f[:3, 0]
        y_new = np.cross(z_new, x_new)
        sy = float(np.sign(y_new @ (mm @ f[:3, 1])))
        sz = trav
        out = np.eye(4)
        out[:3, 0], out[:3, 1], out[:3, 2] = x_new, y_new, z_new
        out[:3, 3] = (m @ np.append(f[:3, 3], 1.0))[:3]
        if rigid_part_from is not None and k >= rigid_part_from:
            if entry_old is None:
                entry_old, entry_new = f.copy(), out.copy()
            out = entry_new @ np.linalg.inv(entry_old) @ f
            templates.append(replace(s, curv=s.curv, before=None, after=None))
        else:
            templates.append(replace(scaled(s, sz, sy), before=None, after=None))
        placed.append(out)
    if not np.allclose(placed[0], np.eye(4), atol=1e-12, rtol=0.0):
        # The folded file's first surface was a mirror: an air anchor keeps s = 0 and so the waist's distance (D19).
        templates.insert(0, make_surface(1))
        placed.insert(0, np.eye(4))
    # Rebuild as a chain: thickness is the axial step, before the rest (order 0), SCBD "keep".
    chain = [make_surface(0, thickness=math.inf)]
    pre = np.eye(4)
    for i, (s, f) in enumerate(zip(templates, placed, strict=True)):
        b = np.linalg.inv(pre) @ f
        before = None
        if not np.allclose(b, np.eye(4), atol=1e-13, rtol=0.0):
            before = Decenter(float(b[0, 3]), float(b[1, 3]), *euler_xyz_deg(b[:3, :3]), 0)
        t = float((np.linalg.inv(f) @ placed[i + 1])[2, 3]) if i + 1 < len(placed) else 0.0
        step = np.eye(4)
        step[2, 3] = t
        pre = f @ step
        chain.append(replace(s, index=i + 1, before=before, after=None, thickness=t, is_stop=i == 0))
    new = build_system(chain, name=f"unfolded {system.name}", wavelengths_um=(WL,), gcat=system.gcat)
    built = [np.asarray(f.matrix) for f in surface_frames(new)]
    worst = max(float(np.max(np.abs(built[j + 1] - f))) for j, f in enumerate(placed))
    return new, n_mirror, worst, m


def run(system, source, n: int = 512, n_max: int = 2048, model: str = "ray"):
    return WavePipeline(
        system, S.GLASS, source, GridSpec(n=n, preview_n=256, n_max=n_max), surface_model=model
    ).build_cache()


def resampled_intensity(field, half: float, n: int, flip: bool) -> np.ndarray:
    """|u|^2 of ``field`` on +-half with n pixels, y negated when ``flip`` (the row flip), cubic in the intensity."""
    from scipy.ndimage import map_coordinates

    d = 2.0 * half / n
    axis = (np.arange(n) - n // 2) * d
    gx, gy = np.meshgrid(axis, -axis if flip else axis)
    xc, yc = S.coords(field)
    rows = (gy - yc[0]) / field.dy
    cols = (gx - xc[0]) / field.dx
    return map_coordinates(S.intensity(field), [rows, cols], order=3, mode="constant", cval=0.0)


def moments(i: np.ndarray, half: float) -> dict[str, float]:
    n = i.shape[0]
    d = 2.0 * half / n
    axis = (np.arange(n) - n // 2) * d
    x, y = np.meshgrid(axis, axis)
    tot = float(i.sum())
    cx, cy = float((i * x).sum() / tot), float((i * y).sum() / tot)
    sxx = float((i * (x - cx) ** 2).sum() / tot)
    syy = float((i * (y - cy) ** 2).sum() / tot)
    sxy = float((i * (x - cx) * (y - cy)).sum() / tot)
    return {"cx": cx, "cy": cy, "sxx": sxx, "syy": syy, "sxy": sxy, "corr": sxy / math.sqrt(sxx * syy)}


def check(name: str, path, n: int, *, rigid_from: int | None = None, half_factor: float = 1.3) -> dict:
    """Folded file against its unfolding, with and without the row flip, and the naive unfolding."""
    system, source = path.system, path.source
    fold = run(system, source, n)
    f_fold = fold.at(fold.s_range()[1])
    unf_sys, n_mirror, worst, m = unfold(system, source)
    unf = run(unf_sys, source, n)
    f_unf = unf.at(unf.s_range()[1])
    s_fold, _s_unf = S.stats(f_fold), S.stats(f_unf)
    half = half_factor * max(s_fold["half_mm"], 1e-3) * 0.5
    half = max(half, 2.5 * max(s_fold["wx"], s_fold["wy"]) + abs(s_fold["cx"]) + abs(s_fold["cy"]))
    i_fold = resampled_intensity(f_fold, half, 512, False)
    odd = n_mirror % 2 == 1
    i_unf = resampled_intensity(f_unf, half, 512, odd)
    i_wrong = resampled_intensity(f_unf, half, 512, not odd)
    den = float(np.linalg.norm(i_fold))
    out = {
        "scene": name,
        "n_mirror": n_mirror,
        "frame_rebuild_err_mm": worst,
        "rel_l2_row_flip": float(np.linalg.norm(i_unf - i_fold)) / den,
        "rel_l2_wrong_flip": float(np.linalg.norm(i_wrong - i_fold)) / den,
        "power_fold": S.power(f_fold),
        "power_unf": S.power(f_unf),
        "moments_fold": moments(i_fold, half),
        "moments_unf_flipped": moments(i_unf, half),
        "warn_fold": S.warn_codes(fold, fold.s_range()[1]),
        "warn_unf": S.warn_codes(unf, unf.s_range()[1]),
    }
    # Chief optical path, folded against unfolded.
    cf, cu = chief_of(system, source), chief_of(unf_sys, source)
    out["chief_opl_err_mm"] = abs(float(cf.opl[-1, 0]) - float(cu.opl[-1, 0]))
    # End frame: the image of the folded frame against the unfolded one (x, -y for an odd product, z, origin).
    ff, fu = np.asarray(f_fold.frame.matrix), np.asarray(f_unf.frame.matrix)
    mm = m[:3, :3]
    sign = -1.0 if odd else 1.0
    errs = (
        mm @ ff[:3, 0] - fu[:3, 0],
        sign * (mm @ ff[:3, 1]) - fu[:3, 1],
        mm @ ff[:3, 2] - fu[:3, 2],
        (m @ np.append(ff[:3, 3], 1.0))[:3] - fu[:3, 3],
    )
    out["frame_err_mm"] = max(float(np.max(np.abs(e))) for e in errs)
    if rigid_from is not None:
        nv_sys, _, _, _ = unfold(system, source, rigid_part_from=rigid_from)
        nv = run(nv_sys, source, n)
        f_nv = nv.at(nv.s_range()[1])
        i_nv = resampled_intensity(f_nv, half, 512, odd)
        out["rel_l2_naive"] = float(np.linalg.norm(i_nv - i_fold)) / den
        out["moments_naive_flipped"] = moments(i_nv, half)
    return out


def source_z(w0: float, waist_z: float = -50.0) -> BenchSource:
    return BenchSource(LaserSource(WL, (w0, w0), 0.0, (1.0, 1.0)), frame_at((0, 0, waist_z), z=(0, 0, 1), x=(1, 0, 0)))


def load(name: str):
    res = load_zmx(ZMX / name, glass=S.GLASS)
    if not res.ok:
        raise ValueError(res.message)
    return res.system


def _pose(position, z, x) -> np.ndarray:
    return frame_at(position, z=z, x=x)


def scenes() -> list[tuple[str, object, int | None]]:
    """(name, path, surface index from which a part is one rigid file) for the parity tests."""
    cyl = load("cyl45.zmx")
    la = load("LA1131.zmx")
    out: list[tuple[str, object, int | None]] = []
    n_fold = (0.0, 1.0, -1.0)  # +z to +y
    # One fold, then the cylinder with its local z along the beam (forward span).
    p = build_path_system(
        [
            Mirror((0, 0, 0), n_fold, None, "M1"),
            ZmxSpan(cyl, _pose((0, 40, 0), (0, 1, 0), (1, 0, 0)), "C"),
            Detector((0, 120, 0), (0, -1, 0)),
        ],
        source_z(1.5),
        OFF,
    )
    out.append(("one fold, cyl45 forward", p, 2))
    # The cylinder first, then a fold: nothing to image after it, the row flip alone.
    p = build_path_system(
        [
            ZmxSpan(cyl, _pose((0, 0, 0), (0, 0, 1), (1, 0, 0)), "C"),
            Mirror((0, 0, 20), n_fold, None, "M1"),
            Detector((0, 60, 20), (0, -1, 0)),
        ],
        source_z(1.5),
        OFF,
    )
    out.append(("cyl45, then one fold", p, None))
    # Two folds, then the cylinder: even product.
    p = build_path_system(
        [
            Mirror((0, 0, 0), n_fold, None, "M1"),
            Mirror((0, 40, 0), (1.0, -1.0, 0.0), None, "M2"),
            ZmxSpan(cyl, _pose((40, 40, 0), (1, 0, 0), (0, 0, 1)), "C"),
            Detector((120, 40, 0), (-1, 0, 0)),
        ],
        source_z(1.5),
        OFF,
    )
    out.append(("two folds, cyl45 forward", p, 3))
    # Three folds, then the cylinder: odd again, and out of the xy plane.
    p = build_path_system(
        [
            Mirror((0, 0, 0), n_fold, None, "M1"),
            Mirror((0, 40, 0), (1.0, -1.0, 0.0), None, "M2"),
            Mirror((40, 40, 0), (-1.0, 0.0, 1.0), None, "M3"),
            ZmxSpan(cyl, _pose((40, 40, 40), (0, 0, 1), (1, 0, 0)), "C"),
            Detector((40, 40, 120), (0, 0, -1)),
        ],
        source_z(1.5),
        OFF,
    )
    out.append(("three folds, cyl45 forward", p, 4))
    # Normal-incidence round trip through the cylinder: the way back runs against local z.
    p = build_path_system(
        [
            ZmxSpan(cyl, _pose((0, 0, 0), (0, 0, 1), (1, 0, 0)), "C"),
            Mirror((0, 0, 20), (0.0, 0.0, 1.0), None, "M1"),
            ZmxSpan(cyl, _pose((0, 0, 0), (0, 0, 1), (1, 0, 0)), "C", reverse=True),
            Detector((0, 0, -60), (0, 0, 1)),
        ],
        source_z(1.5, -50.0),
        OFF,
    )
    out.append(("cyl45 round trip, normal incidence", p, None))
    # A tilted, decentred singlet after a fold: the chief leaves the axis.
    pose = _pose((0.5, 40, 0.3), (0.0, math.cos(0.03), math.sin(0.03)), (1, 0, 0))
    p = build_path_system(
        [Mirror((0, 0, 0), n_fold, None, "M1"), ZmxSpan(la, pose, "L"), Detector((0, 90, 2.0), (0, -1, 0))],
        source_z(1.0),
        OFF,
    )
    out.append(("one fold, LA1131 tilted and decentred", p, 2))
    # A decentred aperture after a fold: it clips one side.
    plate = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                thickness=2.0,
                glass_name="N-BK7",
                is_stop=True,
                apertures=(Aperture("circ", 0.0, 1.5, 1.5, 0.0, 0.8, False),),
            ),
            make_surface(2, thickness=0.0),
            make_surface(3),
        ],
        name="plate with decentred aperture",
        wavelengths_um=(WL,),
        gcat=("SCHOTT",),
    )
    p = build_path_system(
        [
            Mirror((0, 0, 0), n_fold, None, "M1"),
            ZmxSpan(plate, _pose((0, 40, 0), (0, 1, 0), (1, 0, 0)), "A"),
            Detector((0, 70, 0), (0, -1, 0)),
        ],
        source_z(1.5),
        OFF,
    )
    out.append(("one fold, plate with decentred aperture", p, 2))
    return out


def replay_check(n: int) -> dict:
    """Replay on the unfolded build against replay on the folded one, an asymmetric input on the build's input plane."""
    cyl = load("cyl45.zmx")
    p = build_path_system(
        [
            Mirror((0, 0, 0), (0.0, 1.0, -1.0), None, "M1"),
            ZmxSpan(cyl, _pose((0, 40, 0), (0, 1, 0), (1, 0, 0)), "C"),
            Detector((0, 120, 0), (0, -1, 0)),
        ],
        source_z(1.5),
        OFF,
    )
    unf_sys, _, _, _ = unfold(p.system, p.source)
    results = []
    grid = GridSpec(n=n, preview_n=256, n_max=2048)
    for system in (p.system, unf_sys):
        pipe = WavePipeline(system, S.GLASS, p.source, grid)
        plane = pipe.input_plane()
        x = (np.arange(plane.shape[1]) - plane.shape[1] // 2) * plane.dx_mm
        y = (np.arange(plane.shape[0]) - plane.shape[0] // 2) * plane.dy_mm
        xx, yy = np.meshgrid(x, y)
        # TEM00 on the source waist plane as an input field, then the same field times a handed shape.
        from optray.contracts.wave_types import FIELD_DTYPE, Field, pilot_from_waist

        pilot = pilot_from_waist((1.5, 1.5), (plane.s_mm, plane.s_mm), plane.s_mm, 1.0, WL, plane.frame)
        base = np.exp(-(xx * xx + yy * yy) / (1.5 * 1.5))
        fld = Field(
            base.astype(FIELD_DTYPE), plane.dx_mm, plane.dy_mm, WL, 1.0, plane.s_mm, "plane", None, None, plane.frame
        )
        cache = WavePipeline(system, S.GLASS, p.source, grid, input_field=(fld, pilot)).build_cache()
        hand = (1.0 + 0.4 * xx / 1.5 + 0.25 * yy / 1.5) * base
        f_in = Field(
            hand.astype(FIELD_DTYPE), plane.dx_mm, plane.dy_mm, WL, 1.0, plane.s_mm, "plane", None, None, plane.frame
        )
        s_end = cache.s_range()[1]
        results.append((cache.replay(f_in, s_end), [c for c, _ in cache.replay_warnings()]))
    half = 2.5 * max(S.stats(results[0][0])["wx"], S.stats(results[0][0])["wy"])
    i_fold = resampled_intensity(results[0][0], half, 512, False)
    i_unf = resampled_intensity(results[1][0], half, 512, True)
    i_wrong = resampled_intensity(results[1][0], half, 512, False)
    den = float(np.linalg.norm(i_fold))
    return {
        "scene": "replay, cyl45 after one fold, handed input",
        "rel_l2_row_flip": float(np.linalg.norm(i_unf - i_fold)) / den,
        "rel_l2_wrong_flip": float(np.linalg.norm(i_wrong - i_fold)) / den,
        "warn_fold": results[0][1],
        "warn_unf": results[1][1],
    }


def elements_at_focus(n: int) -> list[dict]:
    """Option 2 removes mirror stations only. A forward file with a plate or a lens at the same focus has none to
    remove:
    does it fail the same way? Reference: own Snell for the first lens, exact Hankel, with k = n*k0 in the plate."""
    out = []
    bfl = S.bfl_la1131()
    n_g = K.n_bk7(WL)
    k0 = 2.0 * math.pi / (WL * 1e-3)
    for w0 in (1.0, 2.0, 2.5, 3.0):
        for delta in (-0.5, 0.0, 0.5):
            t_p = 1.0
            d = bfl + delta
            t_after = 150.0
            s = [make_surface(0, thickness=math.inf)]
            s.append(
                make_surface(
                    1,
                    curv=K.LA1131_CURV,
                    thickness=K.LA1131_CT,
                    glass_name="N-BK7",
                    semi_diameter=12.7,
                    semi_diameter_auto=False,
                    is_stop=True,
                )
            )
            s.append(make_surface(2, thickness=d, semi_diameter=12.7, semi_diameter_auto=False))
            s.append(make_surface(3, thickness=t_p, glass_name="N-BK7", semi_diameter=12.7, semi_diameter_auto=False))
            s.append(make_surface(4, thickness=t_after, semi_diameter=12.7, semi_diameter_auto=False))
            s.append(make_surface(5))
            system = build_system(s, name="LA1131 + plate at focus", wavelengths_um=(WL,), stop_index=1)
            r_max = max(3.6 * w0, 3.0) * 4.5
            n_h = 9000 if r_max > 16.0 else 6000
            h = K.Hankel(min(r_max, 16.0), n_h)
            u = K.la1131_first_pass(h, w0, 20.0, WL)
            u = h.prop(h.prop(h.prop(u, d, k0), t_p, n_g * k0), t_after, k0) * math.sqrt(0.5 * math.pi * w0 * w0)
            row = {"scene": "plate at focus", "w0": w0, "delta": delta}
            for mode, patch in (("asis", 2.0), ("fitoff", math.inf)):
                import optray.wave.pipeline as P

                P.M2_ROUTE_MIN = patch
                try:
                    cache = S.build(system, w0, n=n)
                    end = cache.s_range()[1]
                    f = cache.at(end)
                    row[f"{mode}_vs_ref"] = S.compare_to_radial(f, h.r, u)["rel_l2"]
                    row[f"{mode}_power"] = S.power(f) / (0.5 * math.pi * w0 * w0)
                    row[f"{mode}_warn"] = S.warn_codes(cache, end)
                except Exception as exc:
                    row[f"{mode}_error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    P.M2_ROUTE_MIN = 2.0
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--only", default="parity,replay,focus")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows: list[dict] = []
    with common.cpu_slots(1):
        if "parity" in args.only:
            for name, path, rigid_from in scenes():
                if isinstance(path, BridgeRejected):
                    row = {"scene": name, "rejected": path.code, "reason": path.reason}
                else:
                    try:
                        row = check(name, path, args.n, rigid_from=rigid_from)
                    except Exception as exc:
                        row = {"scene": name, "error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps(row, default=float), flush=True)
                rows.append(row)
        if "replay" in args.only:
            row = replay_check(args.n)
            print(json.dumps(row, default=float), flush=True)
            rows.append(row)
        if "focus" in args.only:
            rows += elements_at_focus(args.n)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, default=float) + "\n")


if __name__ == "__main__":
    main()
