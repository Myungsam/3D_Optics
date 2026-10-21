"""Glass resolution and dispersion contract (contract v1).

Implements plan §2.3(d): refractiveindex.info DB subset (pinned commit), the
8-step name resolution order, ``match_type``/``provenance`` reporting, and the
no-extrapolation ``GlassRangeError`` rule (AC-4, AC-1 range report), with I0
decisions C3, D4 and F-glass-1..8.

Units: wavelengths in µm. MIRROR is never a glass (D4): the loader sets
``Surface.is_mirror`` and does not call ``resolve``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from optray.contracts.zmx_types import LensSystem

GLASS_DB_COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
"""``polyanskiy/refractiveindex.info-database`` commit the bundled DB is built from."""

MatchType = Literal["exact", "alias", "proxy", "model", "missing"]
"""``exact``: catalog/name match; ``alias``: same material, other name; ``proxy``: nearby
material (GUI badge + batch warning); ``model``: nd/vd Conrady model glass; ``missing``: unresolved."""

DispersionFormula = Literal[
    "formula 1",
    "formula 2",
    "formula 3",
    "formula 4",
    "formula 5",
    "formula 6",
    "formula 7",
    "formula 8",
    "formula 9",
    "tabulated n",
    "tabulated nk",
    "conrady",
]
"""refractiveindex.info YAML ``type`` values the DB keeps, plus ``conrady`` for model glass.

Per material the first DATA entry whose type is a formula, ``tabulated n`` or ``tabulated nk``
wins (a second formula is a build-report warning). ``tabulated nk`` keeps only the n column.
``tabulated k`` and ``tabulated n2`` are not refractive-index data and are skipped; a material
with no usable entry is absent from the DB (F-glass-1/4/5)."""

MODEL_GLASS_CATALOG = "MODEL"
MODEL_GLASS_WL_RANGE_UM: tuple[float, float] = (0.3, 2.5)
"""Conventional range of Conrady model glass, with a "모델 유리" warning (F-glass-6)."""


class ResolutionStep(IntEnum):
    """Plan §2.3(d) resolution order; exact names before wildcards (A9)."""

    MIRROR = 1
    BLANK_MODEL = 2
    EXACT_ALIAS = 3
    CATALOG_EXACT = 4
    SUPPLEMENT = 5
    SUFFIX_ALIAS = 6
    GLAS_LINE_MODEL = 7
    UNRESOLVED = 8


@dataclass(frozen=True)
class GlassRecord:
    """One dispersion entry of ``data/glass/glass_db.json``; ``data/glass/parts/<cat>.json`` is a
    JSON list of ``dataclasses.asdict(GlassRecord)`` (F-glass-8).

    - ``catalog``: SCHOTT, OHARA, HOYA, CDGM, ..., MAIN (crystals), MODEL; step 4 orders by GCAT.
    - ``coefficients``: the raw YAML coefficient list, leading c0 included, no re-indexing
      (F-glass-3). For ``conrady``: ``(n0, A, B)`` with ``n(λ) = n0 + A/λ + B/λ^3.5`` and B = 0
      (F-glass-6).
    - ``wl_range_um``: valid (λmin, λmax), never extrapolated. Formulas use the YAML
      ``wavelength_range``; tabulated types use the (first, last) table wavelength (F-glass-2).
    """

    name: str
    catalog: str
    db_path: str  # e.g. "specs/schott/optical/N-BK7.yml" or "main/SiO2/nk/Malitson.yml"
    formula: DispersionFormula
    coefficients: tuple[float, ...]
    wl_range_um: tuple[float, float]
    tabulated: tuple[tuple[float, float], ...] = ()  # (λ µm, n) for tabulated types
    birefringent: bool = False  # ordinary index (o) only; caller adds a warning


@dataclass(frozen=True)
class AliasEntry:
    """One row of ``data/glass/aliases.toml``. ``wildcard`` rows are suffix rules (step 6);
    the others are exact-name aliases (step 3)."""

    name: str  # ZMX GLAS name, or a pattern when wildcard (e.g. "*_MOLD")
    target_db_path: str
    match_type: Literal["alias", "proxy"]
    provenance: str
    wildcard: bool
    molded: bool = False


@dataclass(frozen=True)
class GlassResolution:
    """Result of :meth:`GlassProvider.resolve`. ``record`` is None for MIRROR and missing."""

    requested_name: str  # GLAS name as written in the ZMX
    match_type: MatchType
    step: ResolutionStep
    record: GlassRecord | None
    provenance: str  # DB path plus reason (aliases.toml / supplement.yaml citation)
    warnings: tuple[str, ...] = ()
    molded: bool = False  # *_MOLD / *_M / D-…M suffix rule
    ordinary_only: bool = False  # birefringent: o index used, e ignored
    model_nd_vd: tuple[float, float] | None = None  # for match_type == "model"


GLASS_RANGE_MESSAGE = "{name} 유효 범위 {wl_min}–{wl_max} µm 밖: {wl} µm"


class GlassRangeError(ValueError):
    """Index requested outside the record's valid range. Blocks computation in the GUI."""

    def __init__(self, glass_name: str, wl_um: float, wl_range_um: tuple[float, float]) -> None:
        super().__init__(
            GLASS_RANGE_MESSAGE.format(name=glass_name, wl_min=wl_range_um[0], wl_max=wl_range_um[1], wl=wl_um)
        )
        self.glass_name = glass_name
        self.wl_um = wl_um
        self.wl_range_um = wl_range_um


class ModelGlassFn(Protocol):
    """``glass/model_glass.model_glass``: Conrady two-term record from (nd, vd) (F-glass-6).

    ``A = ((nd − 1)/vd) / (1/λF − 1/λC)``, ``n0 = nd − A/λd``, ``B = 0``, with λd, λF, λC from
    the ``ac04`` constants; ``catalog = MODEL_GLASS_CATALOG``, ``wl_range_um =
    MODEL_GLASS_WL_RANGE_UM``.
    """

    def __call__(self, nd: float, vd: float) -> GlassRecord: ...


class IndexFormulaFn(Protocol):
    """``glass/formulas.refractive_index``: n of ``record`` at ``wl_um`` (scalar or array, same
    shape out). Raises ``GlassRangeError`` outside ``wl_range_um`` (F-glass-7)."""

    def __call__(
        self, record: GlassRecord, wl_um: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]: ...


@runtime_checkable
class GlassProvider(Protocol):
    """The ``glass`` argument of ``trace``, ``cardinal_points``, pipelines and sessions."""

    def resolve(
        self,
        glass_name: str,
        *,
        gcat: Sequence[str] = (),
        glas_fields: Sequence[str] = (),
        surface_index: int | None = None,
    ) -> GlassResolution:
        """Run the 8-step order. Never raises; unresolved -> ``match_type == "missing"``.
        ``resolve("MIRROR")`` (not called by the loader, D4) returns ``step=MIRROR``,
        ``match_type="exact"``, ``record=None``."""
        ...

    def index(self, resolution: GlassResolution, wl_um: float) -> float:
        """Real refractive index (scalar). Raises ``GlassRangeError`` outside ``wl_range_um`` and
        ``ValueError`` when ``resolution.record`` is None (MIRROR, missing)."""
        ...

    def indices(self, system: LensSystem, wl_um: float) -> tuple[float, ...]:
        """Index of the medium after each surface (entry i follows ``system.surfaces[i]``), air = 1.
        v1.6: a COORDBRK repeats the medium before it (it does not change the medium, Zemax).
        After a mirror the entry repeats the medium before it with a positive index (D4); the
        tracer owns the direction sign. Raises ``GlassRangeError`` (C3)."""
        ...
