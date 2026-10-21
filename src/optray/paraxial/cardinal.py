"""Cardinal points and conjugates from the reduced (e2) system matrix (M3a, decision (e)).

The system matrix ``M = Mₙ ⋯ M₁`` (``[y, n·u]``, det = 1) maps the plane at the SURF 1 vertex to
the plane at the last *real* surface vertex: the image surface (the last surface) and the gap
before it are dropped, because the ZMX image distance need not be the paraxial BFL. With
``M = [[A, B], [C, D]]``:

- ``EFL = −1/C`` (air-equivalent, ``f = 1/Φ``); the focal lengths are ``n_obj·EFL`` and ``n_img·EFL``;
- ``BFL = −n_img·A/C`` from the last real vertex, ``FFL = n_obj·D/C`` from the first vertex
  (signed along the propagation direction: negative for a positive lens);
- ``H′ = s_last + BFL − n_img·EFL`` and ``H = s_first + FFL + n_obj·EFL`` (absolute unfolded s, D19).

Mirrors: the reduced angle ``n·u`` with Zemax's signed index (``n′ = −n``) and folded slope equals
``|n|`` times the slope in the unfolded s frame, so every distance here uses ``|n|``; the sign
lives only inside ``reduced.element_matrices``. A concave mirror then has ``EFL > 0`` and its focus
at ``s_vertex + EFL``.

An afocal system (``|C|`` within ``AFOCAL_REL_TOL`` of the element powers) gives
``efl = bfl = ffl = inf`` and NaN principal planes. ``conjugate`` solves ``B_total = 0`` directly,
which is exactly the H/H′ Gauss result and also holds for afocal systems.
"""

from __future__ import annotations

import math
from functools import reduce

import numpy as np

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import AxisName, Cardinal, ElementMatricesFn
from optray.contracts.zmx_types import LensSystem
from optray.paraxial.reduced import element_matrices as reduced_element_matrices

AFOCAL_REL_TOL = 1e-10
"""``|C|`` at or below this times the sum of the element powers ``Σ|Cᵢ|`` is afocal: round-off in
``C`` scales with the powers, so the test is independent of units and focal-length scale."""


def _setup(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    axis: AxisName,
    element_matrices: ElementMatricesFn | None,
) -> tuple[np.ndarray, float, float, float, float, float]:
    """(M, s_first, s_last, n_obj, n_img, Σ|Cᵢ|) from SURF 1 to the last real surface; indices
    are positive (unfolded frame)."""
    fn = element_matrices if element_matrices is not None else reduced_element_matrices
    last = len(system.surfaces) - 1
    image_labels = {f"S{last}", f"gap{last - 1}-{last}"}
    elements = [e for e in fn(system, wl_um, glass, axis) if e[0] not in image_labels]
    if not elements:
        raise ValueError("system has no elements before the image surface")
    mats = [np.asarray(e[1], dtype=np.float64) for e in elements]
    matrix = reduce(lambda acc, m: m @ acc, mats, np.eye(2))
    power_scale = float(sum(abs(m[1, 0]) for m in mats))
    media = glass.indices(system, wl_um)
    return matrix, elements[0][2], elements[-1][2], abs(media[0]), abs(media[last - 1]), power_scale


def cardinal_points(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    axis: AxisName = "y",
    *,
    element_matrices: ElementMatricesFn | None = None,
) -> Cardinal:
    """``CardinalPointsFn``. ``element_matrices`` defaults to ``paraxial.reduced.element_matrices``;
    tests inject hand-built matrices labelled as reduced.py does (``S<i>``, ``gap<i>-<i+1>``)."""
    m, s_first, s_last, n_obj, n_img, power_scale = _setup(system, wl_um, glass, axis, element_matrices)
    a, c, d = m[0, 0], m[1, 0], m[1, 1]
    if abs(c) <= AFOCAL_REL_TOL * power_scale:
        inf, nan = math.inf, math.nan
        return Cardinal(inf, inf, inf, nan, nan, axis, wl_um)
    efl = -1.0 / c
    bfl = -n_img * a / c
    ffl = n_obj * d / c
    return Cardinal(
        efl_mm=float(efl),
        bfl_mm=float(bfl),
        ffl_mm=float(ffl),
        h_s_mm=float(s_first + ffl + n_obj * efl),
        hp_s_mm=float(s_last + bfl - n_img * efl),
        axis=axis,
        wl_um=wl_um,
    )


def nodal_points(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    axis: AxisName = "y",
    *,
    element_matrices: ElementMatricesFn | None = None,
) -> tuple[float, float]:
    """Nodal points (N, N′) in s: the principal planes shifted by ``(n_img − n_obj)·EFL``
    (equal to H, H′ when both outer media match; a mirror's are at its vertex in unfolded s).
    NaN for an afocal system."""
    card = cardinal_points(system, wl_um, glass, axis, element_matrices=element_matrices)
    _, _, _, n_obj, n_img, _ = _setup(system, wl_um, glass, axis, element_matrices)
    shift = (n_img - n_obj) * card.efl_mm
    return card.h_s_mm + shift, card.hp_s_mm + shift


def conjugate(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    s_obj_mm: float,
    *,
    element_matrices: ElementMatricesFn | None = None,
) -> tuple[float, float]:
    """``ConjugateFn`` on the y axis: (image s in mm, lateral magnification) for an object plane
    at unfolded ``s_obj_mm``. An object at the front focal point returns ``(inf, inf)``."""
    m, s_first, s_last, n_obj, n_img, _ = _setup(system, wl_um, glass, "y", element_matrices)
    t_obj = np.array([[1.0, (s_first - s_obj_mm) / n_obj], [0.0, 1.0]])
    (a, b), (c, d) = m @ t_obj
    if abs(d) == 0.0:
        return math.inf, math.inf
    e = -n_img * b / d
    return float(s_last + e), float(a + e * c / n_img)
