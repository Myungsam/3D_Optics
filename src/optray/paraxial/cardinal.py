"""Cardinal points and conjugates from the reduced (e2) system matrix (M3a, decision (e)).

The system matrix ``M = Mₙ ⋯ M₁`` (``[y, n·u]``, det = 1) maps the plane at the first element's
vertex to the plane at the last element's vertex. With ``M = [[A, B], [C, D]]``:

- ``EFL = −1/C`` (air-equivalent, ``f = 1/Φ``); the focal lengths are ``n_obj·EFL`` and ``n_img·EFL``;
- ``BFL = −n_img·A/C`` from the last vertex, ``FFL = n_obj·D/C`` from the first vertex (signed
  along the propagation direction: negative for a positive lens);
- ``H′ = s_last + BFL − n_img·EFL`` and ``H = s_first + FFL + n_obj·EFL`` (unfolded s, D19).

An afocal system (``C = 0``) gives ``efl = bfl = ffl = inf`` and NaN principal planes.
``conjugate`` solves ``B_total = 0`` directly, which is exactly the H/H′ Gauss result and also
holds for afocal systems.
"""

from __future__ import annotations

import importlib
import math
from functools import reduce

import numpy as np

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import AxisName, Cardinal, ElementMatricesFn
from optray.contracts.zmx_types import LensSystem

AFOCAL_C_TOL = 1e-12
"""|C| (1/mm) below this is treated as afocal (EFL beyond 1e12 mm)."""


def _default_element_matrices() -> ElementMatricesFn:
    return importlib.import_module("optray.paraxial.reduced").element_matrices


def _setup(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    axis: AxisName,
    element_matrices: ElementMatricesFn | None,
) -> tuple[np.ndarray, float, float, float, float]:
    """(M, s_first, s_last, n_obj, n_img); indices carry the mirror direction sign."""
    fn = element_matrices if element_matrices is not None else _default_element_matrices()
    elements = fn(system, wl_um, glass, axis)
    if not elements:
        raise ValueError("system has no elements")
    matrix = reduce(lambda acc, e: np.asarray(e[1], dtype=np.float64) @ acc, elements, np.eye(2))
    media = glass.indices(system, wl_um)
    n_obj = media[0]
    n_img = media[-1] * (-1.0) ** sum(1 for s in system.surfaces[1:] if s.is_mirror)
    return matrix, elements[0][2], elements[-1][2], n_obj, n_img


def cardinal_points(
    system: LensSystem,
    wl_um: float,
    glass: GlassProvider,
    axis: AxisName = "y",
    *,
    element_matrices: ElementMatricesFn | None = None,
) -> Cardinal:
    """``CardinalPointsFn``. ``element_matrices`` defaults to ``paraxial.reduced.element_matrices``
    (resolved lazily); tests inject hand-built matrices."""
    m, s_first, s_last, n_obj, n_img = _setup(system, wl_um, glass, axis, element_matrices)
    a, c, d = m[0, 0], m[1, 0], m[1, 1]
    if abs(c) < AFOCAL_C_TOL:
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
    (equal to H, H′ when both outer media match). NaN for an afocal system."""
    card = cardinal_points(system, wl_um, glass, axis, element_matrices=element_matrices)
    _, _, _, n_obj, n_img = _setup(system, wl_um, glass, axis, element_matrices)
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
    m, s_first, s_last, n_obj, n_img = _setup(system, wl_um, glass, "y", element_matrices)
    t_obj = np.array([[1.0, (s_first - s_obj_mm) / n_obj], [0.0, 1.0]])
    (a, b), (c, d) = m @ t_obj
    if abs(d) == 0.0:
        return math.inf, math.inf
    e = -n_img * b / d
    return float(s_last + e), float(a + e * c / n_img)
