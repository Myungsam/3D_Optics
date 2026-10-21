"""Glass resolution and dispersion contract (contract v0).

Implements plan §2.3(d): refractiveindex.info DB subset (pinned commit), the
8-step name resolution order, ``match_type``/``provenance`` reporting, and the
no-extrapolation ``GlassRangeError`` rule (AC-4, AC-1 range report).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, Protocol, runtime_checkable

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
"""refractiveindex.info YAML ``type`` values, plus ``conrady`` for nd/vd model glass (2-term)."""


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
    """One dispersion entry of ``data/glass/glass_db.json``."""

    name: str
    db_path: str  # e.g. "specs/schott/optical/N-BK7.yml" or "main/SiO2/nk/Malitson.yml"
    formula: DispersionFormula
    coefficients: tuple[float, ...]
    wl_range_um: tuple[float, float]  # valid (λmin, λmax); never extrapolated
    tabulated: tuple[tuple[float, float], ...] = ()  # (λ µm, n) for tabulated types
    birefringent: bool = False  # ordinary index (o) only; caller adds a warning


@dataclass(frozen=True)
class GlassResolution:
    requested_name: str  # GLAS name as written in the ZMX
    match_type: MatchType
    step: ResolutionStep
    record: GlassRecord | None  # None for MIRROR and missing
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
        """Run the 8-step order. Never raises; unresolved -> ``match_type == "missing"``."""
        ...

    def index(self, resolution: GlassResolution, wl_um: float) -> float:
        """Real refractive index; raises ``GlassRangeError`` outside ``wl_range_um``."""
        ...

    def indices(self, system: LensSystem, wl_um: float) -> tuple[float, ...]:
        """Index of the medium after each surface (entry i follows ``system.surfaces[i]``).
        Mirrors keep the incoming medium's positive index; direction sign is the tracer's job."""
        ...
