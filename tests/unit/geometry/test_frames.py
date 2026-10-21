"""Global surface frames and unfolded s (plan §3.1, M2, F13, D19; AC-5, AC-7(2) tolerance [ac07])."""

from __future__ import annotations

import dataclasses
import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.zmx_types import Aperture, Decenter, DecodedText, LensSystem
from optray.geometry.frames import (
    DEFAULT_SCBD_AFTER,
    SCBD_AFTER_RULES,
    coordbrk_decenter,
    decenter_transform,
    surface_frames,
    vertex_s_mm,
)
from optray.zmx.lexer import lex

DATA = Path(__file__).parents[2] / "data"
AC07 = tomllib.loads((DATA / "ac_constants.toml").read_text("utf8"))["ac07"]
TOL = AC07["tol_frame_origin_mm"]
FOCUS_TOL = 1e-9  # mm; OAP focus / chief-ray direction (frames compose ~10 float ops on O(100) mm)
INF = math.inf


# --- helpers -------------------------------------------------------------------------


def rot(frame: Frame) -> np.ndarray:
    return np.array(frame.matrix)[:3, :3]


def org(frame: Frame) -> np.ndarray:
    return np.array(frame.matrix)[:3, 3]


def rx(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def std(i: int, thickness: float, **kw) -> zt.Surface:
    return zt.make_surface(i, "STANDARD", thickness=thickness, **kw)


def cb(i: int, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, order=0.0, thickness=0.0) -> zt.Surface:
    parm = tuple(enumerate((dx, dy, tx, ty, tz, order), start=1))
    return zt.make_surface(i, "COORDBRK", parm=parm, thickness=thickness)


def scbd(dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, order=0) -> Decenter:
    return Decenter(dx, dy, tx, ty, tz, order)


def mirror(i: int, thickness: float, **kw) -> zt.Surface:
    return std(i, thickness, is_mirror=True, **kw)


def assert_frame(frame: Frame, rotation, origin, tol: float = TOL) -> None:
    np.testing.assert_allclose(rot(frame), rotation, rtol=0, atol=tol)
    np.testing.assert_allclose(org(frame), origin, rtol=0, atol=tol)


def assert_rigid(frames: list[Frame]) -> None:
    for f in frames:
        m = np.array(f.matrix)
        assert m[3].tolist() == [0.0, 0.0, 0.0, 1.0]
        r = m[:3, :3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), rtol=0, atol=TOL)
        assert abs(np.linalg.det(r) - 1.0) <= TOL


# --- fixtures, hand-built from tests/data/zmx (load.py is W2) -----------------------

C_MPD = -1.153122908714379787e-02
DY_MPD = -3.592102448428e01

PS810_CLAP = Aperture("circ", 0.0, 12.7, 12.7, 0.0, 0.0, False)  # SURF 2 FLAP, SURF 3 CLAP (1.27E+1)

FIXTURES: dict[str, LensSystem] = {
    "plate_coordbrk20": zt.build_system(
        [
            std(0, INF),
            cb(1, tx=20.0),
            std(2, 10.0, glass_name="N-BK7", is_stop=True),
            std(3, 0.0),
            cb(4, tx=-20.0, order=1.0, thickness=20.0),
            std(5, 0.0),
        ]
    ),
    "plate_scbd20": zt.build_system(
        [
            std(0, INF),
            std(1, 10.0, glass_name="N-BK7", is_stop=True, before=scbd(tx=20.0)),
            std(2, 20.0, before=scbd()),
            std(3, 0.0),
        ]
    ),
    "mirror_fold": zt.build_system(
        [
            std(0, INF),
            std(1, 50.0),
            cb(2, tx=45.0),
            mirror(3, 0.0, is_stop=True),
            cb(4, tx=45.0, thickness=-40.0),
            std(5, 0.0),
        ]
    ),
    "MPD124-M01": zt.build_system(
        [
            std(0, INF),
            std(1, 76.199999999999989),
            mirror(
                2,
                -43.360512242138306,
                curv=C_MPD,
                conic=-1.0,
                is_stop=True,
                before=scbd(dy=DY_MPD),
                apertures=(Aperture("circ", 0.0, 12.699999999999999, 12.699999999999999, 0.0, -DY_MPD, False),),
            ),
            cb(3, tx=-45.0),
            std(4, 0.0),
        ]
    ),
    "PS810-A": zt.build_system(
        [
            std(0, INF),
            std(1, 5.0),
            std(2, 3.862088, glass_name="N-BK7", is_stop=True, apertures=(PS810_CLAP,)),
            std(3, 10.0, before=scbd(tx=3.883), apertures=(PS810_CLAP,)),
            std(4, 0.0, before=scbd(tx=-3.883)),
        ]
    ),
}


def _lexed_surfaces(name: str) -> dict[int, dict[str, tuple[str, ...]]]:
    raw = (DATA / "zmx" / f"{name}.zmx").read_bytes()
    text = raw.decode("utf-16") if raw.startswith(b"\xff\xfe") else raw.decode("utf-8-sig")
    doc = lex(DecodedText(text=text, encoding="test"))
    out: dict[int, dict[str, tuple[str, ...]]] = {}
    for block in doc.surfaces:
        kws: dict[str, tuple[str, ...]] = {}
        for tok in block.tokens:
            key = f"PARM{tok.fields[0]}" if tok.keyword == "PARM" else tok.keyword
            kws[key] = tok.fields
        out[block.index] = kws
    return out


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_hand_built_fixture_matches_zmx_file(name):
    lexed = _lexed_surfaces(name)
    system = FIXTURES[name]
    assert sorted(lexed) == [s.index for s in system.surfaces]
    for s in system.surfaces:
        kws = lexed[s.index]
        assert s.kind == kws.get("TYPE", ("STANDARD",))[0]
        assert s.thickness == float(kws["DISZ"][0])
        assert s.is_mirror == (kws.get("GLAS", ("",))[0] == "MIRROR")
        assert s.curv == float(kws["CURV"][0])
        assert s.conic == float(kws.get("CONI", ("0",))[0])
        if "CLAP" in kws or "FLAP" in kws:  # FLAP has no inner radius (D20 contract mapping)
            obdc = [float(v) for v in kws.get("OBDC", ("0", "0"))]
            clap = [float(v) for v in kws.get("CLAP", kws.get("FLAP"))]
            r_min = clap[0] if "CLAP" in kws else 0.0
            assert s.apertures == (Aperture("circ", r_min, clap[1], clap[1], obdc[0], obdc[1], False),)
        else:
            assert s.apertures == ()
        if s.kind == "COORDBRK":
            assert s.parm_dense(6) == tuple(float(kws[f"PARM{i}"][1]) for i in range(1, 7))
        if "SCBD" in kws:
            f = [float(v) for v in kws["SCBD"]]
            assert s.before == Decenter(f[3], f[4], f[5], f[6], f[7], int(f[1]))
        else:
            assert s.before is None
        assert "SCAD" not in kws and s.after is None


# --- contract shape -----------------------------------------------------------------


def test_entrypoint_resolves_to_surface_frames():
    module, func = ENTRYPOINTS["surface_frames"].split(":")
    assert getattr(importlib.import_module(module), func) is surface_frames


def test_default_rule_is_one_of_the_rules():
    assert SCBD_AFTER_RULES == ("keep", "restore")
    assert DEFAULT_SCBD_AFTER in SCBD_AFTER_RULES


@pytest.mark.parametrize("rule", SCBD_AFTER_RULES)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_frames_are_hashable_rigid_and_one_per_surface(name, rule):
    system = FIXTURES[name]
    frames = surface_frames(system, scbd_after=rule)
    assert len(frames) == len(system.surfaces)
    assert all(isinstance(f, Frame) for f in frames)
    assert all(type(v) is float for f in frames for row in f.matrix for v in row)
    assert frames == surface_frames(system, scbd_after=rule)
    assert set(frames) <= set(surface_frames(system, scbd_after=rule))
    assert_rigid(frames)


def test_empty_system_and_bad_arguments():
    empty = dataclasses.replace(FIXTURES["PS810-A"], surfaces=())
    assert surface_frames(empty) == []
    assert vertex_s_mm(empty) == []
    with pytest.raises(ValueError, match="scbd_after"):
        surface_frames(FIXTURES["plate_scbd20"], scbd_after="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="order"):
        decenter_transform(scbd(dx=1.0, order=2))


# --- straight systems, mirrors and s (D19) -------------------------------------------


def test_straight_system_is_translation_along_z_and_matches_s():
    system = zt.build_system([std(0, 12.5), std(1, 3.0), std(2, 7.25), std(3, 0.1), std(4, 0.0)])
    frames = surface_frames(system)
    s = vertex_s_mm(system)
    assert s == [-12.5, 0.0, 3.0, 10.25, 10.35]
    assert frames[1] == IDENTITY_FRAME
    for f, sk in zip(frames, s, strict=True):
        assert rot(f).tolist() == np.eye(3).tolist()
        assert org(f).tolist() == [0.0, 0.0, sk]


def test_infinite_object_distance():
    frames = surface_frames(FIXTURES["PS810-A"])
    assert rot(frames[0]).tolist() == np.eye(3).tolist()
    assert org(frames[0]).tolist() == [0.0, 0.0, -INF]
    assert np.isfinite(np.array([f.matrix for f in frames[1:]])).all()
    assert vertex_s_mm(FIXTURES["PS810-A"])[0] == -INF


def test_mirror_keeps_frame_and_negative_disz_goes_back():
    system = zt.build_system([std(0, 10.0), std(1, 20.0), mirror(2, -15.0), std(3, 0.0)])
    frames = surface_frames(system)
    for f, z in zip(frames, (-10.0, 0.0, 20.0, 5.0), strict=True):
        assert_frame(f, np.eye(3), (0.0, 0.0, z))
    assert vertex_s_mm(system) == [-10.0, 0.0, 20.0, 35.0]


# --- tilt and decenter conventions -----------------------------------------------------


def _single_cb_frame(**kw) -> Frame:
    return surface_frames(zt.build_system([std(0, 1.0), cb(1, **kw), std(2, 0.0)]))[1]


def test_tilt_signs_are_right_handed():
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    np.testing.assert_allclose(rot(_single_cb_frame(tx=30.0))[:, 2], (0, -s, c), atol=TOL)
    np.testing.assert_allclose(rot(_single_cb_frame(ty=30.0))[:, 2], (s, 0, c), atol=TOL)
    np.testing.assert_allclose(rot(_single_cb_frame(tz=30.0))[:, 0], (c, s, 0), atol=TOL)


def test_order_flag_decenter_then_tilt_vs_tilt_then_decenter():
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert_frame(_single_cb_frame(dy=5.0, tx=30.0, order=0.0), rx(30), (0, 5, 0))
    assert_frame(_single_cb_frame(dy=5.0, tx=30.0, order=1.0), rx(30), (0, 5 * c, 5 * s))
    # tilt sequence: order 0 = Rx·Ry, order 1 = Ry·Rx
    assert_frame(_single_cb_frame(tx=90.0, ty=90.0), [[0, 0, 1], [1, 0, 0], [0, 1, 0]], (0, 0, 0))
    assert_frame(_single_cb_frame(tx=90.0, ty=90.0, order=1.0), [[0, 1, 0], [0, 0, -1], [-1, 0, 0]], (0, 0, 0))
    # any non-zero COORDBRK order flag means "tilt then decenter"; missing PARMs are 0
    assert coordbrk_decenter(cb(1, dx=1.0, order=2.0)).order == 1
    assert coordbrk_decenter(zt.make_surface(1, "COORDBRK")) == Decenter(0, 0, 0, 0, 0, 0)


def test_coordbrk_disz_is_along_the_new_axis():
    frames = surface_frames(zt.build_system([std(0, 1.0), cb(1, dx=2.0, tx=20.0, thickness=10.0), std(2, 0.0)]))
    assert_frame(frames[2], rx(20), np.array([2.0, 0.0, 0.0]) + 10.0 * rx(20)[:, 2])


def _random_decenters(n: int, seed: int) -> list[Decenter]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        dx, dy = rng.uniform(-50, 50, 2)
        tx, ty, tz = rng.uniform(-180, 180, 3)
        out.append(Decenter(float(dx), float(dy), float(tx), float(ty), float(tz), int(rng.integers(0, 2))))
    return out


def _neg(d: Decenter) -> Decenter:
    return Decenter(-d.dx, -d.dy, -d.tx_deg, -d.ty_deg, -d.tz_deg, 1 - d.order)


@pytest.mark.parametrize("d", _random_decenters(40, 7))
def test_coordbrk_restore_round_trip(d):
    cb_d = zt.make_surface(2, "COORDBRK", parm=tuple(enumerate((d.dx, d.dy, d.tx_deg, d.ty_deg, d.tz_deg, d.order), 1)))
    n = _neg(d)
    cb_n = zt.make_surface(
        3, "COORDBRK", thickness=7.0, parm=tuple(enumerate((n.dx, n.dy, n.tx_deg, n.ty_deg, n.tz_deg, n.order), 1))
    )
    frames = surface_frames(zt.build_system([std(0, 5.0), std(1, 3.0), cb_d, cb_n, std(4, 0.0)]))
    assert_rigid(frames)
    assert_frame(frames[3], np.eye(3), (0, 0, 3.0))
    assert_frame(frames[4], np.eye(3), (0, 0, 10.0))


@pytest.mark.parametrize("d", _random_decenters(20, 11))
def test_scbd_restore_rule_equals_explicit_reverse_scad(d):
    def system(before, after):
        return zt.build_system([std(0, 5.0), std(1, 4.0, before=before, after=after), std(2, 6.0), std(3, 0.0)])

    plain = surface_frames(system(None, None))
    restored = surface_frames(system(d, None), scbd_after="restore")
    explicit = surface_frames(system(d, _neg(d)), scbd_after="keep")
    for a, b, c in zip(plain[2:], restored[2:], explicit[2:], strict=True):
        assert_frame(b, rot(a), org(a))
        assert_frame(c, rot(a), org(a))
    # the surface itself carries the SCBD in both rules
    assert restored[1] == surface_frames(system(d, None), scbd_after="keep")[1]
    assert_rigid(restored)


def test_scad_applies_under_both_rules():
    s = zt.build_system([std(0, 1.0), std(1, 2.0, after=scbd(dx=1.0, tx=10.0)), std(2, 0.0)])
    keep, restore = surface_frames(s, scbd_after="keep"), surface_frames(s, scbd_after="restore")
    assert keep == restore
    assert_frame(keep[1], np.eye(3), (0, 0, 0))
    assert_frame(keep[2], rx(10), np.array([1.0, 0.0, 0.0]) + 2.0 * rx(10)[:, 2])


def test_surface_zero_decenters_keep_surface_one_pre_frame_at_origin():
    after = scbd(dx=1.0, dy=-2.0, tx=10.0, ty=-5.0, order=0)
    for rule in SCBD_AFTER_RULES:
        for s0 in (std(0, 5.0, after=after), std(0, 5.0, before=after)):
            frames = surface_frames(zt.build_system([s0, std(1, 1.0), std(2, 0.0)]), scbd_after=rule)
            assert_frame(frames[1], np.eye(3), (0, 0, 0))
            assert_rigid(frames)
    # SURF 0 with only a SCAD: S0 · A · T(DISZ0) = I
    f0 = surface_frames(zt.build_system([std(0, 5.0, after=after), std(1, 0.0)]))[0]
    ra, oa = decenter_transform(after)
    r_post, o_post = rot(f0) @ ra, rot(f0) @ oa + org(f0)
    np.testing.assert_allclose(r_post, np.eye(3), atol=TOL)
    np.testing.assert_allclose(o_post + 5.0 * r_post[:, 2], 0.0, atol=TOL)


@pytest.mark.parametrize("rule", SCBD_AFTER_RULES)
def test_scbd_on_surface_zero_is_ignored(rule):
    before = scbd(dx=1.0, dy=-2.0, tx=10.0, ty=-5.0)
    plain = surface_frames(zt.build_system([std(0, 5.0), std(1, 1.0), std(2, 0.0)]), scbd_after=rule)
    with_scbd = surface_frames(zt.build_system([std(0, 5.0, before=before), std(1, 1.0), std(2, 0.0)]), scbd_after=rule)
    assert with_scbd == plain


# --- fixture geometry ----------------------------------------------------------------


def test_plate_coordbrk20():
    frames = surface_frames(FIXTURES["plate_coordbrk20"])
    back = 10.0 * rx(20)[:, 2]
    assert_frame(frames[1], rx(20), (0, 0, 0))
    assert_frame(frames[2], rx(20), (0, 0, 0))
    assert_frame(frames[3], rx(20), back)
    # the order-1 COORDBRK restores the orientation (the vertex stays where the plate put it)
    assert_frame(frames[4], np.eye(3), back)
    assert_frame(frames[5], np.eye(3), back + (0, 0, 20.0))
    assert vertex_s_mm(FIXTURES["plate_coordbrk20"]) == [-INF, 0.0, 0.0, 10.0, 10.0, 30.0]


def test_plate_scbd20_both_rules():
    system = FIXTURES["plate_scbd20"]
    keep = surface_frames(system, scbd_after="keep")
    z = rx(20)[:, 2]
    assert_frame(keep[1], rx(20), (0, 0, 0))
    assert_frame(keep[2], rx(20), 10.0 * z)
    assert_frame(keep[3], rx(20), 30.0 * z)
    restore = surface_frames(system, scbd_after="restore")
    assert_frame(restore[1], rx(20), (0, 0, 0))
    assert_frame(restore[2], np.eye(3), (0, 0, 10.0))
    assert_frame(restore[3], np.eye(3), (0, 0, 30.0))
    assert vertex_s_mm(system) == [-INF, 0.0, 10.0, 30.0]


@pytest.mark.parametrize("rule", SCBD_AFTER_RULES)
def test_mirror_fold(rule):
    frames = surface_frames(FIXTURES["mirror_fold"], scbd_after=rule)
    mirror_vertex = np.array([0.0, 0.0, 50.0])
    assert_frame(frames[1], np.eye(3), (0, 0, 0))
    assert_frame(frames[2], rx(45), mirror_vertex)
    assert_frame(frames[3], rx(45), mirror_vertex)
    # Zemax fold recipe: CB(tilt 45, DISZ 0) -> mirror (DISZ 0) -> CB(tilt 45, DISZ -40) -> image.
    # The -40 leg runs along -z of the second CB frame (rx(90)), i.e. +y: the reflected chief ray.
    assert_frame(frames[4], rx(90), mirror_vertex)
    image = mirror_vertex + (0.0, 40.0, 0.0)
    assert_frame(frames[5], rx(90), image)
    assert vertex_s_mm(FIXTURES["mirror_fold"]) == [-INF, 0.0, 50.0, 50.0, 50.0, 90.0]


def test_infinite_disz_after_a_fold_keeps_residual_axis_components_zero():
    # Two 45 deg tilts make the axis exactly -y only up to a ~6e-17 z residue; inf * 6e-17 must not leak into z.
    system = zt.build_system(
        [std(0, INF), std(1, 50.0), cb(2, tx=45.0), mirror(3, 0.0), cb(4, tx=45.0, thickness=INF), std(5, 0.0)]
    )
    origin = org(surface_frames(system)[5])
    assert origin.tolist() == [0.0, -INF, 50.0]


def _oap_focus_and_hit(vertex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parabola (conic −1) with vertex frame = identity rotation at ``vertex``: the axial
    chief ray (global y = 0) hits at local y = −vertex_y and reflects to the focus."""
    y = -vertex[1]
    hit = np.array([0.0, 0.0, vertex[2] + C_MPD * y * y / 2.0])
    focus = vertex + (0.0, 0.0, 1.0 / (2.0 * C_MPD))
    return focus, hit


def test_mpd124_keep_puts_image_at_the_oap_focus_normal_to_the_chief_ray():
    frames = surface_frames(FIXTURES["MPD124-M01"], scbd_after="keep")
    vertex = np.array([0.0, DY_MPD, 76.199999999999989])
    assert_frame(frames[2], np.eye(3), vertex)
    image = vertex + (0.0, 0.0, -43.360512242138306)
    assert_frame(frames[3], rx(-45), image)
    assert_frame(frames[4], rx(-45), image)
    focus, hit = _oap_focus_and_hit(vertex)
    assert np.linalg.norm(org(frames[4]) - focus) < FOCUS_TOL
    chief = (focus - hit) / np.linalg.norm(focus - hit)
    np.testing.assert_allclose(chief, -rot(frames[4])[:, 2], atol=FOCUS_TOL)
    s = vertex_s_mm(FIXTURES["MPD124-M01"])
    assert s[:3] == [-INF, 0.0, 76.199999999999989]
    assert s[3] == s[4] == 76.199999999999989 + 43.360512242138306


def test_mpd124_restore_moves_image_off_the_focus():
    frames = surface_frames(FIXTURES["MPD124-M01"], scbd_after="restore")
    vertex = np.array([0.0, DY_MPD, 76.199999999999989])
    assert_frame(frames[2], np.eye(3), vertex)
    assert_frame(frames[3], rx(-45), (0.0, 0.0, 76.199999999999989 - 43.360512242138306))
    focus, _ = _oap_focus_and_hit(vertex)
    assert np.linalg.norm(org(frames[4]) - focus) == pytest.approx(-DY_MPD, abs=FOCUS_TOL)


def test_ps810_both_rules():
    system = FIXTURES["PS810-A"]
    back = np.array([0.0, 0.0, 8.862088])
    keep = surface_frames(system, scbd_after="keep")
    assert_frame(keep[2], np.eye(3), (0, 0, 5.0))
    assert_frame(keep[3], rx(3.883), back)
    # keep: the second SCBD undoes the wedge tilt, the image plane is normal to +z again
    assert_frame(keep[4], np.eye(3), back + 10.0 * rx(3.883)[:, 2])
    restore = surface_frames(system, scbd_after="restore")
    assert_frame(restore[3], rx(3.883), back)
    assert_frame(restore[4], rx(-3.883), back + (0, 0, 10.0))
    assert vertex_s_mm(system) == pytest.approx([-INF, 0.0, 5.0, 8.862088, 18.862088], abs=TOL)
