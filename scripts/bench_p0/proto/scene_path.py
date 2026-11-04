"""``tests/data/bench_scenes.py`` data + one arm → bridge path elements (lane sheet row p0-bridge).

Quick use, after ``import common``::

    from proto.bridge import BridgeRejected, chief_opl_mm, run_arm
    from proto.scene_path import arm_path, resolved, scene_led
    from tests.data.bench_scenes import s_mich_l, s_s

    scene = resolved(s_mich_l(1.0))              # lens rules filled in from the ZMX at rule.wl_um; no rule: unchanged
    paths = [arm_path(scene, arm) for arm in scene.arms]    # PathSystem or BridgeRejected per arm
    arms = [run_arm(p, grid) for p in paths]     # ArmField: .field in bench coordinates, .opl_mm from the waist

    led_scene = s_s(d_um=50.0)                   # an LED scene builds on the on-axis emitter point (PointSource)
    path = arm_path(led_scene, led_scene.arms[0])
    led = scene_led(led_scene, path)             # LedSource for emitter_input / point_field

``arm_path(scene, arm, options=BenchOptions(), wl_um=None, na=None)``: ``arm`` is an ``Arm`` or an index. A scene with a
lens rule is resolved first. ``wl_um`` overrides the scene's wavelength in the source (``bridge.with_wavelength`` does
the same to a finished path, ``bridge.chief_opl_mm(path, wl)`` gives the OPL alone). ``na`` overrides a point source's
cone; by default it is ``led_section.cone_na``, the pattern's 3 θ and the first rim, so the build sizes its window as an
LED section would. Rule 6 takes the LED's 1/e² half angle θ, not that cone, so a part well above 5 w gets no aperture.

``arm_elements(scene, arm)``, ``scene_source(scene, wl_um, na)``, ``lens_values(rule)``, ``load_part(name)``,
``plate_system(thickness_mm, glass, radius_mm)``: the pieces of ``arm_path``.

Token mapping (``arm.path``; the last token is the detector id): ``<id>:R`` on a mirror or splitter is ``Mirror``,
``<id>:T`` on a splitter is ``Pass``, ``<id>:P`` is ``IdealLens``, or a ``ZmxSpan`` from SURF 1 to the surface before
the image for ``lens_zmx`` and the two faces for ``plate``. Light travelling against a part's ``normal`` (from the last
vertex to this part's position) walks a ``lens_zmx`` or ``plate`` backwards, as the scene module says.
``params["x_axis"]`` of a ``lens_zmx`` part sets the file's local x in the bench; without it any perpendicular is taken
(the test lenses are round).
"""

from __future__ import annotations

import math
from functools import cache

import common
import numpy as np

from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Spectrum
from optray.contracts.zmx_types import LensSystem, build_system, make_surface
from optray.paraxial.cardinal import cardinal_points
from optray.sources.led_section import GAUSS_CONE_WIDTHS, LED_MAX_NA, cone_na
from optray.zmx.load import load_zmx
from proto.bridge import (
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    IdealLens,
    Mirror,
    Pass,
    PathElement,
    PathSystem,
    ZmxSpan,
    build_path_system,
    default_glass,
    frame_at,
)
from tests.data.bench_scenes import Arm, LensRule, LensValues, Scene, resolve


@cache
def load_part(name: str) -> LensSystem:
    """A file of ``tests/data/zmx`` by name. A file that will not load is a defect of the scene: ``ValueError``."""
    result = load_zmx(common.zmx_path(name), glass=default_glass())
    if not result.ok or result.system is None:
        raise ValueError(f"{name}: {result.message}")
    return result.system


def lens_values(rule: LensRule) -> LensValues:
    """EFL, BFL (file order, from the last real vertex) and vertex-to-vertex thickness of the rule's lens at its λ."""
    system = load_part(rule.zmx)
    card = cardinal_points(system, rule.wl_um, default_glass())
    thickness = sum(system.surfaces[k].thickness for k in range(1, len(system.surfaces) - 2))
    return LensValues(efl_mm=card.efl_mm, bfl_mm=card.bfl_mm, thickness_mm=thickness)


def resolved(scene: Scene) -> Scene:
    """``scene`` with its lens rule filled in from the ZMX (plan: "간격 2·EFL 보정" and the like)."""
    return scene if scene.rule is None else resolve(scene, lens_values(scene.rule))


def plate_system(thickness_mm: float, glass_name: str, radius_mm: float) -> LensSystem:
    """A parallel plate as a two-face synthetic file."""
    faces = {"semi_diameter": radius_mm, "semi_diameter_auto": False}
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=thickness_mm, glass_name=glass_name, **faces),
            make_surface(2, thickness=0.0, **faces),
            make_surface(3),
        ],
        name="plate",
        gcat=("SCHOTT",),
    )


def _point_na(scene: Scene) -> float:
    """The pattern's accepted NA as ``led_section`` takes it, before any rim."""
    src = scene.source
    half_diag = 0.5 * math.hypot(*(src.emitter_mm or (0.0, 0.0)))
    distance = _first_distance(scene)
    tan_t = math.tan(min(GAUSS_CONE_WIDTHS * src.theta_rad, 0.5 * math.pi - 1e-6)) + half_diag / distance
    return min(math.sin(math.atan(tan_t)), LED_MAX_NA)


def _first_distance(scene: Scene) -> float:
    first = scene.part(scene.arms[0].path[0].split(":")[0])
    return math.dist(scene.source.position, first.position)


def scene_source(scene: Scene, wl_um: float | None = None, na: float | None = None) -> BenchSource:
    """The scene's source on the bench: a laser, or an LED's on-axis emitter point as a ``PointSource``."""
    src = scene.source
    wl = src.wl_um if wl_um is None else wl_um
    frame = frame_at(src.position, src.direction, src.x_axis)
    if src.kind == "laser":
        return BenchSource(LaserSource(wl, (src.w_mm, src.w_mm), 0.0, (src.m2, src.m2)), frame)
    if src.kind == "led":
        cone = _point_na(scene) if na is None else na
        return BenchSource(PointSource(wl, (0.0, 0.0), 1.0, cone), frame, src.theta_rad)
    raise ValueError(f"unknown source kind {src.kind!r}")


def scene_led(scene: Scene, path: PathSystem | None = None) -> LedSource:
    """The scene's LED for ``emitter_input``; ``distance_mm`` is the path's when given (it is ignored there anyway)."""
    src = scene.source
    if src.kind != "led":
        raise ValueError(f"{scene.name} has no LED")
    distance = path.source.distance_mm if path is not None else _first_distance(scene)
    return LedSource(src.emitter_mm, Spectrum(src.wl_um, src.fwhm_um), "gaussian", src.theta_rad, distance)


def _lens_span(system: LensSystem, position, normal, x_axis, part: str, against: bool) -> ZmxSpan:
    return ZmxSpan(system, frame_at(position, normal, x_axis), part, reverse=against)


def arm_elements(scene: Scene, arm: Arm) -> list[PathElement]:
    """The arm's token list as bridge elements (module docstring). ``scene`` must be resolved."""
    if not arm.path or arm.path[-1] != arm.detector:
        raise ValueError(f"arm path {arm.path} must end at its detector {arm.detector!r}")
    elements: list[PathElement] = []
    here = np.asarray(scene.source.position, dtype=np.float64)
    heading = np.asarray(scene.source.direction, dtype=np.float64)
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        part = scene.part(part_id)
        if part.position is None:
            raise ValueError(f"{scene.name}: part {part_id} has no position; resolve the scene's lens rule first")
        position = np.asarray(part.position, dtype=np.float64)
        step = position - here
        travel = step if float(np.linalg.norm(step)) > 0.0 else heading
        against = float(travel @ np.asarray(part.normal, dtype=np.float64)) < 0.0
        if part.kind in ("mirror", "splitter") and event == "R":
            elements.append(Mirror(part.position, part.normal, part.radius_mm, part.id))
        elif part.kind == "splitter" and event == "T":
            elements.append(Pass(part.position, part.normal, part.radius_mm, part.id))
        elif part.kind == "lens_ideal" and event == "P":
            elements.append(IdealLens(part.position, part.normal, part.params["f_mm"], part.radius_mm, part.id))
        elif part.kind == "lens_zmx" and event == "P":
            system = load_part(part.params["zmx"])
            elements.append(_lens_span(system, part.position, part.normal, part.params.get("x_axis"), part.id, against))
        elif part.kind == "plate" and event == "P":
            system = plate_system(part.params["thickness_mm"], part.params["glass"], part.radius_mm)
            elements.append(_lens_span(system, part.position, part.normal, None, part.id, against))
        else:
            raise ValueError(f"{scene.name}: token {token!r} does not fit part kind {part.kind!r}")
        here = position
    detector = next(d for d in scene.detectors if d.id == arm.detector)
    elements.append(Detector(detector.position, detector.normal, detector.id))
    return elements


def arm_path(
    scene: Scene,
    arm: Arm | int,
    options: BenchOptions = BenchOptions(),  # noqa: B008 - frozen
    *,
    wl_um: float | None = None,
    na: float | None = None,
) -> PathSystem | BridgeRejected:
    """One arm of a scene through the bridge (module docstring)."""
    scene = resolved(scene)
    arm = scene.arms[arm] if isinstance(arm, int) else arm
    elements = arm_elements(scene, arm)
    path = build_path_system(elements, scene_source(scene, wl_um, na), options)
    if na is not None or scene.source.kind != "led" or isinstance(path, BridgeRejected):
        return path
    wanted = cone_na(path.system, scene_led(scene, path))
    if wanted == path.source.na:
        return path
    return build_path_system(elements, scene_source(scene, wl_um, wanted), options)
