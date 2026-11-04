"""Reference scenes of the optical-bench plan as pure data (plan §7 lines 742-764, §6.4b, AC-24).

P0 has no ``BenchDocument``, so these are plain frozen dataclasses and small helpers with no ``optray``
import; infra converts them after contract v1.16. Coordinates are bench mm, wavelengths µm, Fresnel is off.

Each scene function takes its scan parameters and returns a ``Scene``:

- ``parts``: ``Part(id, kind, position, normal, radius_mm, params)``. ``kind`` uses the plan's ``PartKind`` words
  (``mirror``, ``splitter``, ``lens_ideal``, ``lens_zmx``, ``plate``). A mirror or splitter normal is a line:
  its sign means nothing. A ``lens_ideal`` normal is its axis.
- ``lens_zmx``: ``position`` is the SURF 1 vertex, ``normal`` is the ZMX local +z in the bench (SURF 1 toward
  SURF 2), ``params["zmx"]`` names a file in ``tests/data/zmx``. Light travelling against ``normal`` crosses
  the lens in reverse order.
- ``plate``: ``position`` is the first face along ``normal``, ``params`` has ``thickness_mm`` and ``glass``.
- ``source``: ``Source``. ``led`` with ``emitter_mm == (0, 0)`` is a single point. ``x_axis`` is the source's local
  x in the bench; local y = ``direction`` × ``x_axis``. ``w_mm`` is the laser w0 or, for an LED, the 1/e² beam
  radius the plan quotes after the collimator (S-LI: at the lens).
- ``detectors``: ``Detector``; ``scene.detector`` is the one the plan's V row refers to.
- ``arms``: ``Arm(detector, signature, path)``. ``signature`` is the AC-24 form (mirror and splitter events plus
  the detector). ``path`` also lists transmissive parts crossed, as ``"<id>:P"``, for the bridge.
- ``v_kind``: V measurement words (``demod``, ``per_pixel``, ``area``, ``pixel``, ``intensity``, ``mutual``,
  ``mutual_area``, ``four_step``). ``targets``: reference numbers the plan quotes, never measured results.
- ``open_items``: IDs in ``PLAN_GAPS`` that this scene depends on. **Read them**: each one is a value the plan
  does not state or states inconsistently. A gap the plan leaves open is filled with a visible assumption;
  a contradicting plan number is kept as the plan wrote it.

Values needing lens data are not numbers here. Such parts have ``position=None`` and ``scene.rule`` names the
rule; the caller computes ``LensValues`` from the ZMX at ``rule.wl_um`` and calls ``resolve(scene, values)``::

    scene = s_l()
    scene = resolve(scene, LensValues(efl_mm=efl, bfl_mm=bfl, thickness_mm=tc))

Rules: ``GAP_2EFL`` puts the two facing convex vertices ±EFL about ``params["mid"]`` (a plano-convex lens has its
principal plane at the convex vertex, so this is the plan's "간격 2·EFL 보정"). ``MIRROR_AT_BFL`` puts the mirror at
``anchor + (thickness + BFL)·axis``.

``SCAN_CASES`` lists the scan points the plan names; ``all_cases()`` builds them (rules still unresolved).

Checked by ``tests/unit/infra/test_bench_scenes.py`` with its own ray kernel.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

Vec3 = tuple[float, float, float]

HENE_UM = 0.6328
LED_UM = 0.53
LED_FWHM_UM = 0.03
NG_BK7_530 = 1.54926  # plan §6.5
COLLIMATOR_F_MM = 100.0
LA1131 = "LA1131.zmx"
AL100200G = "AL100200G.zmx"

GAP_2EFL = "gap_2efl"
MIRROR_AT_BFL = "mirror_at_bfl"

X: Vec3 = (1.0, 0.0, 0.0)
Y: Vec3 = (0.0, 1.0, 0.0)
Z: Vec3 = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Part:
    id: str
    kind: str
    position: Vec3 | None
    normal: Vec3
    radius_mm: float
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Source:
    kind: str  # "laser" | "led"
    position: Vec3  # laser waist or emitter centre
    direction: Vec3
    x_axis: Vec3
    wl_um: float
    w_mm: float
    fwhm_um: float = 0.0
    m2: float = 1.0
    emitter_mm: tuple[float, float] | None = None  # LED full size (local x, local y)
    theta_rad: float | None = None  # LED Gaussian 1/e² half angle


@dataclass(frozen=True)
class Detector:
    id: str
    position: Vec3
    normal: Vec3
    u_axis: Vec3  # first in-plane axis; v = normal × u
    half_width_mm: float
    n_px: int


@dataclass(frozen=True)
class Arm:
    detector: str
    signature: tuple[str, ...]
    path: tuple[str, ...]


@dataclass(frozen=True)
class LensRule:
    name: str
    zmx: str
    wl_um: float
    params: dict[str, Any]


@dataclass(frozen=True)
class LensValues:
    efl_mm: float
    bfl_mm: float
    thickness_mm: float


@dataclass(frozen=True)
class Scene:
    name: str
    scan: dict[str, Any]
    parts: tuple[Part, ...]
    source: Source
    detectors: tuple[Detector, ...]
    field_n: int
    arms: tuple[Arm, ...]
    v_kind: tuple[str, ...]
    rule: LensRule | None = None
    targets: dict[str, Any] = field(default_factory=dict)
    open_items: tuple[str, ...] = ()

    def part(self, part_id: str) -> Part:
        return next(p for p in self.parts if p.id == part_id)

    @property
    def detector(self) -> Detector:
        return self.detectors[0]

    def arms_at(self, detector_id: str) -> tuple[Arm, ...]:
        return tuple(a for a in self.arms if a.detector == detector_id)


def _unit(x: float, y: float, z: float) -> Vec3:
    r = math.sqrt(x * x + y * y + z * z)
    return (x / r, y / r, z / r)


def _rotated(v: Vec3, axis: Vec3, angle_rad: float) -> Vec3:
    """Rodrigues rotation of ``v`` about the unit vector ``axis``."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ax, ay, az = axis
    vx, vy, vz = v
    dot = ax * vx + ay * vy + az * vz
    cx, cy, cz = ay * vz - az * vy, az * vx - ax * vz, ax * vy - ay * vx
    return (
        vx * c + cx * s + ax * dot * (1.0 - c),
        vy * c + cy * s + ay * dot * (1.0 - c),
        vz * c + cz * s + az * dot * (1.0 - c),
    )


def _along(p: Vec3, axis: Vec3, t: float) -> Vec3:
    return (p[0] + t * axis[0], p[1] + t * axis[1], p[2] + t * axis[2])


def _arm(*path: str) -> Arm:
    return Arm(path[-1], tuple(t for t in path if not t.endswith(":P")), path)


def resolve(scene: Scene, lens: LensValues) -> Scene:
    """Return ``scene`` with its lens-dependent positions numeric. ``lens`` is taken at ``scene.rule.wl_um``."""
    rule = scene.rule
    if rule is None:
        return scene
    if rule.name == GAP_2EFL:
        mid, axis = rule.params["mid"], rule.params["axis"]
        moved = {
            rule.params["first"]: _along(mid, axis, -lens.efl_mm),
            rule.params["second"]: _along(mid, axis, lens.efl_mm),
        }
    elif rule.name == MIRROR_AT_BFL:
        anchor, axis = rule.params["anchor"], rule.params["axis"]
        moved = {rule.params["mirror"]: _along(anchor, axis, lens.thickness_mm + lens.bfl_mm)}
    else:
        raise ValueError(f"unknown lens rule {rule.name!r}")
    return replace(scene, parts=tuple(replace(p, position=moved.get(p.id, p.position)) for p in scene.parts), rule=None)


def d_for_u_um(u: float, a_mm: float, wl_um: float = LED_UM, f_mm: float = COLLIMATOR_F_MM) -> float:
    """Shear for a given ``u = a·d/(λ·f)`` (plan §6.4)."""
    return u * wl_um * f_mm / a_mm


def delta_t_for_opd_mm(opd_um: float, d_um: float) -> float:
    """Trombone travel giving OPD ``opd_um`` at shear ``d_um``: Δ = d − 2Δ_t (plan §6.4b)."""
    return (d_um - opd_um) * 1e-3 / 2.0


# ---------------------------------------------------------------------------------------------------------------------
# Building blocks: S-Mich and S-MZ (plan 744-745), collimator (746), trombone (670)
# ---------------------------------------------------------------------------------------------------------------------


def _mich_parts(r_bs: float, r_m: float, alpha_mrad: float = 0.0, m1_offset_mm: float = 0.0) -> list[Part]:
    return [
        Part("BS", "splitter", (0.0, 0.0, 0.0), _unit(0.0, -1.0, 1.0), r_bs, {"R": 0.5}),
        Part("M1", "mirror", (0.0, 100.0 + m1_offset_mm, 0.0), _rotated((0.0, -1.0, 0.0), X, alpha_mrad * 1e-3), r_m),
        Part("M2", "mirror", (0.0, 0.0, 100.0), (0.0, 0.0, -1.0), r_m),
    ]


def _mich_detector(half_width_mm: float, n_px: int, y_mm: float = -50.0) -> tuple[Detector, ...]:
    return (Detector("D", (0.0, y_mm, 0.0), Y, X, half_width_mm, n_px),)


def _mich_arms(
    head: tuple[str, ...] = (),
    m1_arm: tuple[str, ...] = (),
    m2_arm: tuple[str, ...] = (),
    tail: tuple[str, ...] = (),
) -> tuple[Arm, ...]:
    return (
        _arm(*head, "BS:R", *m1_arm, "M1:R", *reversed(m1_arm), "BS:T", *tail, "D"),
        _arm(*head, "BS:T", *m2_arm, "M2:R", *reversed(m2_arm), "BS:R", *tail, "D"),
    )


def _mz_parts(
    length_mm: float,
    r_m: float,
    r_bs: float,
    d_mm: float = 0.0,
    alpha_mrad: float = 0.0,
    r1: float = 0.5,
    r2: float = 0.5,
) -> list[Part]:
    n = _unit(1.0, -1.0, 0.0)
    return [
        Part("BS1", "splitter", (0.0, 0.0, 0.0), n, r_bs, {"R": r1}),
        Part("M_A", "mirror", (length_mm + d_mm, 0.0, 0.0), (-n[0], -n[1], 0.0), r_m),
        Part("M_B", "mirror", (0.0, length_mm, 0.0), _rotated(n, Z, alpha_mrad * 1e-3), r_m),
        Part("BS2", "splitter", (length_mm, length_mm, 0.0), n, r_bs, {"R": r2}),
    ]


def _mz_detectors(length_mm: float, half_width_mm: float, n_px: int) -> tuple[Detector, ...]:
    return (
        Detector("D1", (length_mm + 50.0, length_mm, 0.0), (-1.0, 0.0, 0.0), Y, half_width_mm, n_px),
        Detector("D2", (length_mm, length_mm + 50.0, 0.0), (0.0, -1.0, 0.0), X, half_width_mm, n_px),
    )


def _mz_arms(head: tuple[str, ...] = (), a_mid: tuple[str, ...] = (), b_mid: tuple[str, ...] = ()) -> tuple[Arm, ...]:
    a = (*head, "BS1:T", "M_A:R", *a_mid)
    b = (*head, "BS1:R", "M_B:R", *b_mid)
    return (_arm(*a, "BS2:R", "D1"), _arm(*b, "BS2:T", "D1"), _arm(*a, "BS2:T", "D2"), _arm(*b, "BS2:R", "D2"))


def _mich_laser(wl_um: float, w0_mm: float) -> Source:
    return Source("laser", (0.0, 0.0, -50.0), Z, X, wl_um, w0_mm)


def _mz_laser(wl_um: float, w0_mm: float) -> Source:
    return Source("laser", (-50.0, 0.0, 0.0), X, Y, wl_um, w0_mm)


def _mich_collimator(radius_mm: float, f_mm: float = COLLIMATOR_F_MM) -> Part:
    return Part("COL", "lens_ideal", (0.0, 0.0, -50.0), Z, radius_mm, {"f_mm": f_mm})


def _mz_collimator(radius_mm: float, f_mm: float = COLLIMATOR_F_MM) -> Part:
    return Part("COL", "lens_ideal", (-50.0, 0.0, 0.0), X, radius_mm, {"f_mm": f_mm})


def _mich_led(
    emitter_mm: tuple[float, float], fwhm_um: float, theta_rad: float, w_mm: float, f_mm: float = COLLIMATOR_F_MM
) -> Source:
    z = -50.0 - f_mm
    return Source("led", (0.0, 0.0, z), Z, X, LED_UM, w_mm, fwhm_um, emitter_mm=emitter_mm, theta_rad=theta_rad)


def _mz_led(emitter_mm: tuple[float, float], fwhm_um: float, w_mm: float) -> Source:
    theta = w_mm / COLLIMATOR_F_MM
    return Source(
        "led", (-50.0 - COLLIMATOR_F_MM, 0.0, 0.0), X, Y, LED_UM, w_mm, fwhm_um, emitter_mm=emitter_mm, theta_rad=theta
    )


def _trombone(
    prefix: str, base: Vec3, axis: Vec3, y1_mm: float, radius_mm: float, delta_t_mm: float = 0.0
) -> list[Part]:
    """§6.4b U-shaped detour rising along +z: T1, T4 in the plane, T2, T3 at H + Δ_t above them. H = 30, span 30."""
    height_mm, span_mm = 30.0, 30.0
    ax, ay, _ = axis
    t1 = _along(base, axis, y1_mm)
    t4 = _along(base, axis, y1_mm + span_mm)
    return [
        Part(f"{prefix}1", "mirror", t1, _unit(-ax, -ay, 1.0), radius_mm),
        Part(f"{prefix}2", "mirror", _along(t1, Z, height_mm + delta_t_mm), _unit(ax, ay, -1.0), radius_mm),
        Part(f"{prefix}3", "mirror", _along(t4, Z, height_mm + delta_t_mm), _unit(-ax, -ay, -1.0), radius_mm),
        Part(f"{prefix}4", "mirror", t4, _unit(ax, ay, 1.0), radius_mm),
    ]


def _trombone_events(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}{i}:R" for i in (1, 2, 3, 4))


# ---------------------------------------------------------------------------------------------------------------------
# Scenes (plan 750-764)
# ---------------------------------------------------------------------------------------------------------------------

# alpha_mrad: (w0, BS radius, M radius, detector half width, detector N), plan 750-752
_MICH_L_ROWS = {
    0.1: (8.0, 57.0, 40.0, 24.0, 256),
    0.25: (3.2, 23.0, 16.0, 10.0, 256),
    0.5: (2.0, 15.0, 10.0, 6.0, 512),
    1.0: (2.0, 15.0, 10.0, 6.0, 512),
    2.0: (2.0, 15.0, 10.0, 6.0, 512),
}


def s_mich_l(alpha_mrad: float) -> Scene:
    """S-Mich-L: laser Michelson, M1 tilted by α."""
    w0, r_bs, r_m, half, n_px = _MICH_L_ROWS[alpha_mrad]
    return Scene(
        "S-Mich-L",
        {"alpha_mrad": alpha_mrad},
        tuple(_mich_parts(r_bs, r_m, alpha_mrad)),
        _mich_laser(HENE_UM, w0),
        _mich_detector(half, n_px),
        256,
        _mich_arms(),
        ("demod",),
        open_items=("G01", "G16"),
    )


def s_mz_l(alpha_mrad: float, r1: float = 0.5, r2: float = 0.5) -> Scene:
    """S-MZ-L: laser Mach-Zehnder, M_B tilted about z by α. ``r1``, ``r2`` are the AC-32 variant (0.8, 0.5)."""
    w0, r_bs, _r_m, half, n_px = _MICH_L_ROWS[alpha_mrad]
    if alpha_mrad < 0.5:
        r_m, gaps = r_bs, ("G02", "G16")  # the plan's row covers α ≥ 0.5 only
    else:
        r_bs, r_m, gaps = 15.0, 15.0, ("G16",)
    return Scene(
        "S-MZ-L",
        {"alpha_mrad": alpha_mrad, "r1": r1, "r2": r2},
        tuple(_mz_parts(100.0, r_m, r_bs, alpha_mrad=alpha_mrad, r1=r1, r2=r2)),
        _mz_laser(HENE_UM, w0),
        _mz_detectors(100.0, half, n_px),
        256,
        _mz_arms(),
        ("demod",),
        open_items=gaps,
    )


def s_t(alpha_mrad: float = 0.0, m1_offset_um: float = 0.0) -> Scene:
    """S-T: temporal coherence. M1 tilted by α and moved along +y by ``m1_offset_um`` (OPD = 2·offset)."""
    return Scene(
        "S-T",
        {"alpha_mrad": alpha_mrad, "m1_offset_um": m1_offset_um},
        (_mich_collimator(10.0), *_mich_parts(15.0, 10.0, alpha_mrad, m1_offset_um * 1e-3)),
        _mich_led((0.0, 0.0), LED_FWHM_UM, 0.02, 2.0),
        _mich_detector(6.0, 512),
        256,
        _mich_arms(head=("COL:P",)),
        ("demod", "per_pixel"),
        open_items=("G01", "G14", "G15", "G16"),
    )


def s_s(d_um: float = 0.0, far: bool = False) -> Scene:
    """S-S: spatial coherence. M_A moved along +x by d. ``far`` selects the 1 × 1 mm emitter with field 512²."""
    a_mm = 1.0 if far else 0.2
    return Scene(
        "S-S",
        {"d_um": d_um, "far": far},
        (_mz_collimator(19.0), *_mz_parts(100.0, 19.0, 19.0, d_mm=d_um * 1e-3)),
        _mz_led((a_mm, a_mm), 0.0, 2.0),
        _mz_detectors(100.0, 8.0, 256),
        512 if far else 256,
        _mz_arms(head=("COL:P",)),
        ("area", "pixel", "intensity"),
        open_items=("G03", "G13", "G14", "G16"),
    )


def s_d(L_mm: float, alpha_mrad: float = 0.0, opd_offset_um: float = 0.0) -> Scene:
    """S-D: S-T + N-BK7 plate of thickness L/2 in the M2 arm (round trip L).

    M1 sits at Δ_peak/2 (Δ_peak = (n_g − 1)·L) so that the group OPD vanishes; ``opd_offset_um`` adds a frame
    offset as M1 arm minus M2 arm (AC-35's L = 10 frame: −213).
    """
    delta_peak_um = (NG_BK7_530 - 1.0) * L_mm * 1e3
    plate = Part("P", "plate", (0.0, 0.0, 50.0), Z, 12.7, {"thickness_mm": L_mm / 2.0, "glass": "N-BK7"})
    return Scene(
        "S-D",
        {"L_mm": L_mm, "alpha_mrad": alpha_mrad, "opd_offset_um": opd_offset_um},
        (_mich_collimator(10.0), *_mich_parts(15.0, 10.0, alpha_mrad, (delta_peak_um + opd_offset_um) * 0.5e-3), plate),
        _mich_led((0.0, 0.0), LED_FWHM_UM, 0.02, 2.0),
        _mich_detector(6.0, 512),
        256,
        _mich_arms(head=("COL:P",), m2_arm=("P:P",)),
        ("demod", "per_pixel"),
        targets={"delta_peak_um": delta_peak_um},
        open_items=("G01", "G12", "G14", "G15", "G16"),
    )


def _lens_pair(
    zmx: str, radius_mm: float, mid_y_mm: float, length_mm: float, wl_um: float
) -> tuple[list[Part], LensRule]:
    """Two lenses with convex faces toward each other on the A arm's +y section (plan 757)."""
    parts = [
        Part("L1", "lens_zmx", None, (0.0, -1.0, 0.0), radius_mm, {"zmx": zmx}),
        Part("L2", "lens_zmx", None, Y, radius_mm, {"zmx": zmx}),
    ]
    rule = LensRule(GAP_2EFL, zmx, wl_um, {"mid": (length_mm, mid_y_mm, 0.0), "axis": Y, "first": "L1", "second": "L2"})
    return parts, rule


def s_l(m_b_tilt_mrad: float = 0.0, lens_mid_y_mm: float = 125.0) -> Scene:
    """S-L: S-MZ L = 250 with two LA1131 in 4f on the A arm. ``scene.rule`` carries the lens gap."""
    length = 250.0
    lenses, rule = _lens_pair(LA1131, 12.7, lens_mid_y_mm, length, HENE_UM)
    return Scene(
        "S-L",
        {"m_b_tilt_mrad": m_b_tilt_mrad, "lens_mid_y_mm": lens_mid_y_mm},
        (*_mz_parts(length, 8.0, 8.0, alpha_mrad=m_b_tilt_mrad), *lenses),
        _mz_laser(HENE_UM, 1.0),
        _mz_detectors(length, 3.0, 256),
        512,
        _mz_arms(a_mid=("L1:P", "L2:P")),
        ("mutual",),
        rule=rule,
        open_items=("G04", "G14", "G16"),
    )


def s_l_al(m_b_tilt_mrad: float = 0.0, lens_mid_y_mm: float = 250.0) -> Scene:
    """S-L-AL: S-L with L = 500, two AL100200G in 4f, w0 = 5 mm. Lens radius = the file's fixed DIAM."""
    length = 500.0
    lenses, rule = _lens_pair(AL100200G, 50.0, lens_mid_y_mm, length, HENE_UM)
    return Scene(
        "S-L-AL",
        {"m_b_tilt_mrad": m_b_tilt_mrad, "lens_mid_y_mm": lens_mid_y_mm},
        (*_mz_parts(length, 36.0, 36.0, alpha_mrad=m_b_tilt_mrad), *lenses),
        _mz_laser(HENE_UM, 5.0),
        _mz_detectors(length, 15.0, 256),
        512,
        _mz_arms(a_mid=("L1:P", "L2:P")),
        ("mutual",),
        rule=rule,
        open_items=("G04", "G05", "G14", "G16"),
    )


def s_ml() -> Scene:
    """S-ML: S-Mich with LA1131 in the M1 arm, convex toward BS, M1 at the lens focus. ``scene.rule`` places M1."""
    parts = _mich_parts(8.0, 8.0)
    m1 = replace(parts[1], position=None)
    lens = Part("LA", "lens_zmx", (0.0, 50.0, 0.0), Y, 12.7, {"zmx": LA1131})
    rule = LensRule(MIRROR_AT_BFL, LA1131, HENE_UM, {"anchor": (0.0, 50.0, 0.0), "axis": Y, "mirror": "M1"})
    return Scene(
        "S-ML",
        {},
        (parts[0], m1, parts[2], lens),
        _mich_laser(HENE_UM, 1.0),
        _mich_detector(3.0, 256),
        512,
        _mich_arms(m1_arm=("LA:P",)),
        ("mutual",),
        rule=rule,
        targets={"bfl_stated_mm": 46.3},
        open_items=("G06", "G14", "G16"),
    )


def s_l_b(
    delta_t_mm: float = 2.933, m_b_tilt_mrad: float = 0.0, lens_mid_y_mm: float = 125.0, trombone_y1_mm: float = 15.0
) -> Scene:
    """S-L-B: S-L + collimator + fixed trombones on both arms; the B arm's moves by Δ_t to cancel the group OPD."""
    length = 250.0
    lenses, rule = _lens_pair(LA1131, 12.7, lens_mid_y_mm, length, LED_UM)
    return Scene(
        "S-L-B",
        {
            "delta_t_mm": delta_t_mm,
            "m_b_tilt_mrad": m_b_tilt_mrad,
            "lens_mid_y_mm": lens_mid_y_mm,
            "trombone_y1_mm": trombone_y1_mm,
        },
        (
            _mz_collimator(12.7),
            *_mz_parts(length, 8.0, 8.0, alpha_mrad=m_b_tilt_mrad),
            *_trombone("Ta", (length, 0.0, 0.0), Y, trombone_y1_mm, 8.0),
            *_trombone("Tb", (0.0, length, 0.0), X, trombone_y1_mm, 8.0, delta_t_mm),
            *lenses,
        ),
        _mz_led((0.0, 0.0), LED_FWHM_UM, 1.0),
        _mz_detectors(length, 3.0, 256),
        512,
        _mz_arms(head=("COL:P",), a_mid=(*_trombone_events("Ta"), "L1:P", "L2:P"), b_mid=_trombone_events("Tb")),
        ("mutual",),
        rule=rule,
        targets={"group_opd_mm": 5.866},
        open_items=("G04", "G07", "G13", "G14", "G16"),
    )


def s_ts(d_um: float = 0.0, delta_t_mm: float = 0.0) -> Scene:
    """S-TS: §6.4b trombone MZ + collimator. M_A +x by d, Tb2 and Tb3 +z by Δ_t; OPD Δ = d − 2Δ_t."""
    length = 100.0
    return Scene(
        "S-TS",
        {"d_um": d_um, "delta_t_mm": delta_t_mm},
        (
            _mz_collimator(17.0),
            *_mz_parts(length, 17.0, 17.0, d_mm=d_um * 1e-3),
            *_trombone("Ta", (length, 0.0, 0.0), Y, 35.0, 17.0),
            *_trombone("Tb", (0.0, length, 0.0), X, 35.0, 17.0, delta_t_mm),
        ),
        _mz_led((0.2, 0.2), LED_FWHM_UM, 2.0),
        _mz_detectors(length, 6.0, 256),
        256,
        _mz_arms(head=("COL:P",), a_mid=_trombone_events("Ta"), b_mid=_trombone_events("Tb")),
        ("mutual_area", "four_step"),
        open_items=("G08", "G13", "G14", "G16"),
    )


def s_ev(m1_offset_mm: float = 0.6) -> Scene:
    """S-EV: S-Mich + collimator f = 50, long emitter axis x, M1 +y by 0.6 mm (OPD 1.2 mm, no shear)."""
    return Scene(
        "S-EV",
        {"m1_offset_mm": m1_offset_mm},
        (_mich_collimator(12.0, f_mm=50.0), *_mich_parts(18.0, 12.0, 0.0, m1_offset_mm)),
        _mich_led((2.0, 0.01), 0.0, 0.04, 2.0, f_mm=50.0),
        _mich_detector(13.0, 256),
        256,
        _mich_arms(head=("COL:P",)),
        ("area", "pixel", "intensity"),
        targets={
            "v_area": 0.6854,
            "v_pixel_center": 0.9875,
            "v_pixel_weighted": 0.888,
            "beam_shift_S_mm": 10.0,
            "m": 25,
        },
        open_items=("G09", "G14", "G16", "G20"),
    )


def s_w() -> Scene:
    """S-W: S-EV with M1 offset 0 (OPD 0, u = 0): only the beam-shift rule sets M."""
    return replace(
        s_ev(0.0),
        name="S-W",
        v_kind=("intensity",),
        targets={"beam_shift_S_mm": 10.0, "m": 15, "rel_l2_max": 5e-3, "neg_m3_rel_l2": 0.27},
        open_items=("G14", "G16", "G20"),
    )


def s_li() -> Scene:
    """S-LI: balanced S-Mich, common ideal lens f = 200 at (0,−50,0), 1:1 image on D at (0,−450,0)."""
    lens = Part("L", "lens_ideal", (0.0, -50.0, 0.0), (0.0, -1.0, 0.0), 20.0, {"f_mm": 200.0})
    source = Source("led", (0.0, 0.0, -150.0), Z, X, LED_UM, 4.0, emitter_mm=(0.1, 0.1), theta_rad=0.01)
    return Scene(
        "S-LI",
        {},
        (*_mich_parts(12.0, 15.0), lens),
        source,
        _mich_detector(0.15, 256, y_mm=-450.0),
        256,
        _mich_arms(tail=("L:P",)),
        ("intensity",),
        targets={"m": (18, 18), "m_brute": (36, 36), "w_local_um": 16.9, "S_over_w": 5.9},
        open_items=("G10", "G11", "G14", "G16"),
    )


def e1b_parity(n_mirrors: int) -> Scene:
    """E1b (plan 398): w0 = 1 mm laser off axis (0.5, 0.3) mm, 1 to 3 x-tilted 45° mirrors, each gap and D at 50 mm."""
    spots = ((0.0, 0.0, 0.0), (0.0, 50.0, 0.0), (0.0, 50.0, 50.0))
    normals = (_unit(0.0, 1.0, -1.0), _unit(0.0, -1.0, 1.0), _unit(0.0, 1.0, -1.0))
    mirrors = tuple(Part(f"M{i + 1}", "mirror", spots[i], normals[i], 15.0) for i in range(n_mirrors))
    last = spots[n_mirrors - 1]
    out = Z if n_mirrors == 2 else Y
    return Scene(
        "E1b",
        {"n_mirrors": n_mirrors},
        mirrors,
        Source("laser", (0.5, 0.3, -50.0), Z, X, HENE_UM, 1.0),
        (Detector("D", _along(last, out, 50.0), (-out[0], -out[1], -out[2]), X, 4.0, 256),),
        256,
        (_arm(*(f"M{i + 1}:R" for i in range(n_mirrors)), "D"),),
        ("centroid",),
        open_items=("G16", "G17"),
    )


def e1g_pair(h_mm: float) -> Scene:
    """AC-62 / E1g pair phase: S-MZ with a decentred weak ideal lens on the A arm, 100 mm before D1."""
    length = 100.0
    lens = Part("L", "lens_ideal", (length + h_mm, 50.0, 0.0), Y, 12.7, {"f_mm": 1000.0})
    return Scene(
        "E1g-pair",
        {"h_mm": h_mm},
        (*_mz_parts(length, 8.0, 8.0), lens),
        _mz_laser(HENE_UM, 1.0),
        _mz_detectors(length, 3.0, 256),
        256,
        _mz_arms(a_mid=("L:P",)),
        ("demod",),
        open_items=("G14", "G16", "G18"),
    )


# E1g single-lens cases (plan 403): (h_mm, theta_deg), with f = 100 and w ∈ {1, 2} mm, scanned over f/cos θ′ ± 2 zR.
E1G_IDEAL_LENS: dict[str, Any] = {
    "f_mm": 100.0,
    "w_mm": (1.0, 2.0),
    "scan_half_range_zR": 2.0,
    "cases": {
        "i": ((0.1, 0.0), (1.0, 0.0), (5.0, 0.0)),
        "ii": ((0.0, 5.0), (0.0, 10.0), (0.0, 20.0)),
        "iii": ((1.0, 10.0), (5.0, 10.0)),
    },
    "focus_ref_mm": {(0.0, 5.0): 100.38, (0.0, 10.0): 101.54, (0.0, 20.0): 106.42, (5.0, 10.0): 102.529},
    "open_items": ("G19",),
}

_U_NEAR = (0.0, 0.5, 1.5, 5.5)
_U_FAR = (2.5, 5.5, 10.5, 30.5, 41.5)

SCAN_CASES: dict[str, tuple[Any, tuple[dict[str, Any], ...]]] = {
    "S-Mich-L": (s_mich_l, tuple({"alpha_mrad": a} for a in _MICH_L_ROWS)),
    "S-MZ-L": (s_mz_l, tuple({"alpha_mrad": a} for a in _MICH_L_ROWS)),
    "S-T": (
        s_t,
        (
            *({"alpha_mrad": a} for a in (0.0, 0.25, 0.5, 1.0, 2.0)),
            {"alpha_mrad": 2.0, "m1_offset_um": 33.0},  # window-straddling frame, OPD 66 µm
        ),
    ),
    "S-S": (
        s_s,
        (
            *({"d_um": d_for_u_um(u, 0.2)} for u in _U_NEAR),
            *({"d_um": d_for_u_um(u, 1.0), "far": True} for u in _U_FAR),
        ),
    ),
    "S-D": (
        s_d,
        (
            *({"L_mm": x} for x in (1.0, 2.0, 5.0, 10.0)),
            {"L_mm": 10.0, "alpha_mrad": 2.0},
            {"L_mm": 10.0, "opd_offset_um": -213.0},
        ),
    ),
    "S-L": (s_l, ({},)),
    "S-L-AL": (s_l_al, ({},)),
    "S-ML": (s_ml, ({},)),
    "S-L-B": (s_l_b, ({},)),
    "S-TS": (
        s_ts,
        (
            {"d_um": 0.0},
            {"d_um": 133.0, "delta_t_mm": delta_t_for_opd_mm(4.0, 133.0)},
            {"d_um": 1391.0, "delta_t_mm": delta_t_for_opd_mm(0.0, 1391.0)},
        ),
    ),
    "S-EV": (s_ev, ({},)),
    "S-W": (s_w, ({},)),
    "S-LI": (s_li, ({},)),
    "E1b": (e1b_parity, tuple({"n_mirrors": n} for n in (1, 2, 3))),
    "E1g-pair": (e1g_pair, tuple({"h_mm": h} for h in (0.1, 1.0, 5.0))),
}


def all_cases() -> Iterator[tuple[str, Scene]]:
    """Yield ``(label, scene)`` for every scan point the plan names."""
    for name, (factory, cases) in SCAN_CASES.items():
        for kwargs in cases:
            label = name + ("" if not kwargs else " " + ",".join(f"{k}={v:g}" for k, v in kwargs.items()))
            yield label, factory(**kwargs)


PLAN_GAPS: dict[str, str] = {
    "G01": "S-Mich-L, S-T, S-D: 'M1 기움' names no axis. Used: normal rotated about +x (fringes along the detector's "
    "v axis). Any axis in the mirror surface gives the same Λ; only the fringe orientation changes. M1's radius is "
    "exactly 5 w, so any tilt falls under bridge rule 6 and adds an iris at 5 w (F36: no effect at r/w ≥ 5).",
    "G02": "S-MZ-L α = 0.1, 0.25: the row gives 'BS, M: 15 (α ≥ 0.5)', ±6, 512², which cannot hold w0 = 8 or 3.2 mm. "
    "Used by the rule (≥ 5w, 45° × √2, ±3w): BS = M = 57 and 23, detector as S-Mich-L (±24, ±10, 256²); "
    "r/w 5.03, 5.06.",
    "G03": "S-S far field (a = 1 mm): detector ±8 is below §6.4's area-V cover S/2 + 3w + |d| at u = 30.5 (8.62 mm) "
    "and u = 41.5 (9.20 mm). Kept ±8 as written; those points need ±9.2 or a smaller u range.",
    "G04": "S-L, S-L-AL, S-L-B: the lens pair's place on the +y section is not stated. Used: centred, y = L/2 "
    "(lens_mid_y_mm); S-L's 4f planes then fall inside the section. M_B tilt '필요 시' has no value: "
    "m_b_tilt_mrad = 0.",
    "G05": "S-L-AL: (a) 4f = 807 mm against L = 500: only the lens gap (403 mm) fits on the +y section, so the 4f "
    "object and image planes fall off it; D1 is not the image plane. (b) '볼록면 마주봄', inherited from S-L, sends "
    "collimated light into the AL100200G plano side, against its design: ray estimate of mutual V 0.811 (flats facing "
    "1.000), −17 waves at 3 w, exit slope 2.8 mrad = 1.9 px per fringe at 3 w, and magnified rim rays miss BS2 at "
    "r/w = 4.68. S-L pays V 0.985 (flats facing 0.999). Orientation kept as written.",
    "G06": "S-ML: BFL 46.3 mm is the 587.6 nm nominal; at 632.8 nm the paraxial BFL is 46.467 mm. The 0.17 mm is "
    "0.33 zR at M1 (zR 0.50 mm) and drops the ray estimate of V from 0.999 to 0.960, beyond the ±2 % AC. Rule "
    "MIRROR_AT_BFL uses the source λ, so M1 lands at y = 101.81, not S-Mich's 100; arm OPD 9.11 mm (laser only). "
    "(0,50,0) read as the convex vertex.",
    "G07": "S-L-B: 'L = 250에 맞춰 좌표 이동' gives no coordinates. L/2 ± 15 puts the trombone inside the 4f; §6.4b's "
    "y = 35, 65 makes Ta4 hit L1. Used: y = 15, 45 on both arms (trombone_y1_mm), before L1 on the A arm.",
    "G08": "S-TS: detector ±6 is below §6.4's area-V cover, and S-TS measures area V: S/2 + 3w + |d| = 6.26 mm at "
    "d = 0, 6.39 at d = 133 µm, 7.65 at d = 1391 µm (S = 0.52 mm, L = 360 mm). Kept ±6 as written.",
    "G09": "S-EV: M1 radius 12 with the 0.6 mm offset: the 5 w ring needs 12.01 mm, r/w = 4.994. Negligible power. "
    "Kept.",
    "G10": "S-LI: BS 12 breaks the 5 w rule on the return pass (w = 3.5 mm at 350 mm from the emitter): the ring "
    "clips at r/w = 2.35; the first pass is fine. The rule needs BS ≥ 26.1 mm. Bridge rule 6 makes it an iris on the "
    "return pass (8.49 mm < 5 w = 17.5 mm). Kept 12 as written.",
    "G11": "S-LI: lens 20 = 5 w on axis, but the emitter corners need 20.07 mm (r/w 4.98). Negligible power. Kept.",
    "G12": "S-D: (0,0,50) read as the plate's first face; its axial place has no OPD effect in the collimated beam.",
    "G13": "S-S, S-TS, S-L-B: θ is not stated. Used θ = w/f (0.02, 0.02, 0.01 rad), as S-T's 'θ = 0.02 rad (w 2 mm)' "
    "shows.",
    "G14": "Every scene crossing a transmissive part: AC-24 defines signatures without lenses or plates. signature "
    "leaves them out; path lists them as '<id>:P'. If PathSignature must list them, only Arm.signature changes.",
    "G15": "S-T, S-D: the AC-33 row says '기울인 검출면' while §6.3 and the S-T row tilt M1 ('검출면을 기울이는 것이 "
    "아니다'). Used M1. The mirror of AC-33's OPD scan is not stated: M1 along +y.",
    "G16": "All scenes, conventions the plan leaves open and the physics does not depend on: detector u_axis, source "
    "x_axis, splitters R = 0.5 (AC-32 overrides), S-MZ collimator at (−50,0,0) with emitter (−150,0,0) by analogy "
    "with S-Mich ('소스 앞 50 mm' read as the laser waist position). ±3 w is about the detector centre: at "
    "α = 2 mrad the tilted arm's chief lands 0.6 mm off centre.",
    "G17": "E1b: wavelength, waist distance, fold direction and detector N are not stated, and '≤ 0.1 px' needs N. "
    "Used 0.6328 µm, waist 50 mm before M1, staircase +z → +y → +z → +y, 256², field 256².",
    "G18": "E1g pair (AC-62): radii, decentre direction and λ are not stated. Used S-MZ L = 100, M = BS = 8, lens "
    "12.7, decentre +x at (100 + h, 50, 0), so 100 mm to D1, 0.6328 µm (AC-62's 190 µm needs it). The '190 µm, 8 px' "
    "edge fringe holds near h = 0; at h = 5 the 5 mrad chief tilt gives 71 µm = 3.0 px at the far edge, below §6.1's "
    "4 px.",
    "G19": "E1g single lens: (iii) f/cos θ′ = 102.529 needs the chief heading toward the axis (h, slope of opposite "
    "sign); the same sign gives 100.794. (iv) tilt angle, (v) aperture radius and the wavelength are not stated, so "
    "the table holds (i) to (iii) only.",
    "G20": "S-EV, S-W: field 256² breaks §6.4's input-tilt rule k·α_max·dx ≤ π/2: 11.1 rad at α_max = 0.02 rad on a "
    "±3 w window (dx 46.9 µm). It needs dx ≤ 6.6 µm, N ≥ 1811, so 2048² = GRID_N_MAX; replay emits nyquist instead "
    "of adapting. §3.2 limit (ii) also trips at ρ = 3 w: 1.44e-4 mm against λ/31 = 1.71e-5 mm. S-S (0.56), S-TS "
    "(0.56) and S-S far (1.39 at 512²) pass. Kept 256² as written; F41 only ever checked these two with a Gaussian "
    "model.",
}
