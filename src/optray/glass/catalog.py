"""GlassProvider: plan §2.3(d) name resolution (A9: exact before wildcard) and index lookup.

Data is injected: ``record_loader`` yields ``GlassRecord`` (the ``parts/*.json`` content),
``aliases`` are ``AliasEntry`` rows (``aliases.toml``), ``supplement`` is an optional record
iterable (step 5) and ``model_glass_fn`` builds Conrady records (step 2/7).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Iterable, Sequence
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from optray.contracts.glass_types import (
    AliasEntry,
    GlassProvider,
    GlassRecord,
    GlassResolution,
    IndexFormulaFn,
    MatchType,
    ModelGlassFn,
    ResolutionStep,
)
from optray.contracts.zmx_types import (
    BLANK_GLASS,
    MIRROR_GLASS,
    MODEL_GLASS_PLACEHOLDER_ND_VD,
    LensSystem,
)
from optray.glass.formulas import refractive_index
from optray.glass.model_glass import model_glass

ORDINARY_ONLY_WARNING = "복굴절: o만"
EXTRAORDINARY_IGNORED_WARNING = "이상광 무시"
EXTRAORDINARY_RAY_WARNING = "이상광(e) 굴절률: {name}"
PROXY_WARNING = "대체 재료(proxy): {name} → {target}"
MOLDED_WARNING = "몰딩 유리를 기본 유리로 대체: {name} → {target}"
MODEL_WARNING = "모델 유리: {name} (nd={nd:g}, vd={vd:g})"


# ZMX GCAT token -> record catalogs searched for it, in order. Tokens absent from the map
# (and not SCHOTT-*) keep exact equality with ``GlassRecord.catalog``.
GCAT_CATALOGS: dict[str, tuple[str, ...]] = {
    "INFRARED": ("CRYSTRAN", "MAIN"),
    "MISC": ("MAIN", "OTHER", "GLASS"),
    "SCHOTT_2000": ("SCHOTT",),
}
# When no GCAT token matches, MAIN (crystals, fused silica) wins over the alphabetical first catalog.
FALLBACK_CATALOG = "MAIN"


def _gcat_catalogs(token: str) -> tuple[str, ...]:
    key = _key(token)
    mapped = GCAT_CATALOGS.get(key)
    if mapped is not None:
        return mapped
    if key.startswith("SCHOTT-"):  # SCHOTT-ROHS and other Schott variants
        return ("SCHOTT",)
    return (key,)


def _key(name: str) -> str:
    return name.strip().upper()


def _is_extraordinary(rec: GlassRecord) -> bool:
    """Birefringent ``-e``/``_e`` record: stores the extraordinary index (never auto-selected)."""
    return rec.birefringent and rec.name.lower().endswith(("-e", "_e"))


def _float(text: object) -> float | None:
    try:
        return float(str(text))
    except ValueError:
        return None


class GlassCatalog:
    def __init__(
        self,
        record_loader: Callable[[], Iterable[GlassRecord]],
        aliases: Sequence[AliasEntry] = (),
        *,
        supplement: Iterable[GlassRecord] = (),
        model_glass_fn: ModelGlassFn = model_glass,
        index_fn: IndexFormulaFn = refractive_index,
    ) -> None:
        self._record_loader = record_loader
        self._aliases = tuple(aliases)
        self._supplement = tuple(supplement)
        self._model_glass_fn = model_glass_fn
        self._index_fn = index_fn
        self._by_name: dict[str, list[GlassRecord]] | None = None
        self._extraordinary: dict[str, GlassRecord] = {}  # exact (case-sensitive) DB name -> -e record
        self._by_path: dict[str, GlassRecord] = {}
        self._cache: dict[tuple, GlassResolution] = {}

    # ---- lookup tables -------------------------------------------------
    def _load(self) -> dict[str, list[GlassRecord]]:
        if self._by_name is None:
            by_name: dict[str, list[GlassRecord]] = {}
            for rec in self._record_loader():
                self._by_path[rec.db_path] = rec
                if _is_extraordinary(rec):
                    self._extraordinary.setdefault(rec.name, rec)
                    continue
                by_name.setdefault(_key(rec.name), []).append(rec)
            for rec in self._supplement:  # step 3 aliases may target a supplement record by db_path
                self._by_path.setdefault(rec.db_path, rec)
            self._by_name = by_name
        return self._by_name

    def _pick(self, records: Sequence[GlassRecord], gcat: Sequence[str]) -> GlassRecord | None:
        """GCAT order first (via GCAT_CATALOGS); otherwise MAIN, then catalogs sorted for determinism."""
        if not records:
            return None
        for token in gcat:
            for cat in _gcat_catalogs(token):
                for rec in records:
                    if _key(rec.catalog) == cat:
                        return rec
        return min(records, key=lambda r: (_key(r.catalog) != FALLBACK_CATALOG, _key(r.catalog), r.db_path))

    def _by_db_path(self, db_path: str) -> GlassRecord | None:
        self._load()
        return self._by_path.get(db_path)

    # ---- resolution ----------------------------------------------------
    def resolve(
        self,
        glass_name: str,
        *,
        gcat: Sequence[str] = (),
        glas_fields: Sequence[str] = (),
        surface_index: int | None = None,
    ) -> GlassResolution:
        name = _key(glass_name)
        if name == MIRROR_GLASS:
            return GlassResolution(glass_name, "exact", ResolutionStep.MIRROR, None, "MIRROR (D4)")
        nd_vd = self._nd_vd(name, glas_fields)
        if name == BLANK_GLASS:
            if nd_vd is not None and nd_vd[0] > 1.0 and nd_vd[1] > 0.0:
                return self._model(glass_name, nd_vd, ResolutionStep.BLANK_MODEL, "___BLANK GLAS nd/vd")
            return self._missing(glass_name, surface_index, "___BLANK nd/vd 없음")

        by_name = self._load()
        gcat = tuple(gcat)

        extra = self._extraordinary.get(glass_name.strip())  # exact DB name only, case-sensitive
        if extra is not None:
            return GlassResolution(
                glass_name, "exact", ResolutionStep.CATALOG_EXACT, extra, extra.db_path,
                (EXTRAORDINARY_RAY_WARNING.format(name=extra.name),),
            )  # fmt: skip

        for entry in self._aliases:  # step 3: exact-name aliases, no wildcard
            if entry.wildcard or _key(entry.name) != name:
                continue
            target = self._by_db_path(entry.target_db_path)
            if target is not None:
                return self._alias_result(glass_name, entry, target, ResolutionStep.EXACT_ALIAS)

        rec = self._pick(by_name.get(name, ()), gcat)  # step 4
        if rec is not None:
            return self._finish(
                GlassResolution(glass_name, "exact", ResolutionStep.CATALOG_EXACT, rec, rec.db_path), rec
            )

        sup = self._pick([r for r in self._supplement if _key(r.name) == name], gcat)  # step 5
        if sup is not None:
            return self._finish(
                GlassResolution(
                    glass_name, "exact", ResolutionStep.SUPPLEMENT, sup, f"supplement: {sup.db_path}"
                ),
                sup,
            )

        wild = [e for e in self._aliases if e.wildcard and fnmatchcase(name, _key(e.name))]
        # more specific (longer literal part) rule first; stable for equal specificity
        wild.sort(key=lambda e: -len(e.name.replace("*", "")))
        for entry in wild:  # step 6
            base = self._suffix_base(name, entry)
            target = self._pick(by_name.get(base, ()), gcat)  # wildcard {base} = resolve by name
            if target is not None:
                return self._alias_result(glass_name, entry, target, ResolutionStep.SUFFIX_ALIAS)

        if nd_vd is not None and nd_vd[0] > 1.0 and nd_vd[1] > 0.0 and nd_vd != MODEL_GLASS_PLACEHOLDER_ND_VD:
            return self._model(glass_name, nd_vd, ResolutionStep.GLAS_LINE_MODEL, "GLAS 줄 nd/vd fallback")
        return self._missing(glass_name, surface_index, "유리 미해결")

    @staticmethod
    def _nd_vd(name: str, glas_fields: Sequence[str]) -> tuple[float, float] | None:
        fields = list(glas_fields)
        if fields and _key(fields[0]) == name:  # name included: nd, vd are fields 4, 5
            fields = fields[1:]
        # after the name: [flag, 0, nd, vd, ...]
        if len(fields) >= 4:
            nd, vd = _float(fields[2]), _float(fields[3])
            if nd is not None and vd is not None:
                return nd, vd
        return None

    @staticmethod
    def _suffix_base(name: str, entry: AliasEntry) -> str:
        literal = _key(entry.name).rsplit("*", 1)[-1]
        return name[: len(name) - len(literal)] if literal else name

    def _alias_result(
        self,
        requested: str,
        entry: AliasEntry,
        target: GlassRecord,
        step: ResolutionStep,
    ) -> GlassResolution:
        warnings: list[str] = []
        if entry.match_type == "proxy":
            warnings.append(PROXY_WARNING.format(name=requested, target=target.name))
        if entry.molded:
            warnings.append(MOLDED_WARNING.format(name=requested, target=target.name))
        res = GlassResolution(
            requested,
            entry.match_type,
            step,
            target,
            f"{target.db_path}; {entry.provenance}",
            tuple(warnings),
            molded=entry.molded,
        )
        return self._finish(res, target)

    @staticmethod
    def _finish(res: GlassResolution, rec: GlassRecord) -> GlassResolution:
        """Add the birefringence note (o index only)."""
        if not rec.birefringent:
            return res
        extra = [ORDINARY_ONLY_WARNING]
        if _key(res.requested_name).endswith(("-E", "_E")):
            extra.append(EXTRAORDINARY_IGNORED_WARNING)
        return GlassResolution(
            res.requested_name, res.match_type, res.step, res.record, res.provenance,
            res.warnings + tuple(extra), molded=res.molded, ordinary_only=True,
            model_nd_vd=res.model_nd_vd,
        )  # fmt: skip

    def _model(
        self, requested: str, nd_vd: tuple[float, float], step: ResolutionStep, why: str
    ) -> GlassResolution:
        nd, vd = nd_vd
        return GlassResolution(
            requested,
            "model",
            step,
            self._model_glass_fn(nd, vd),
            f"{why}: nd={nd:g}, vd={vd:g}",
            (MODEL_WARNING.format(name=requested, nd=nd, vd=vd),),
            model_nd_vd=nd_vd,
        )

    @staticmethod
    def _missing(requested: str, surface_index: int | None, why: str) -> GlassResolution:
        where = f" (SURF {surface_index})" if surface_index is not None else ""
        match_type: MatchType = "missing"
        return GlassResolution(
            requested, match_type, ResolutionStep.UNRESOLVED, None, f"{why}: {requested}{where}"
        )

    # ---- index ---------------------------------------------------------
    def index(self, resolution: GlassResolution, wl_um: float) -> float:
        if resolution.record is None:
            raise ValueError(f"굴절률 없음: {resolution.requested_name} ({resolution.match_type})")
        return float(self._index_fn(resolution.record, wl_um))

    def indices(self, system: LensSystem, wl_um: float) -> tuple[float, ...]:
        out: list[float] = []
        previous = 1.0
        for surf in system.surfaces:
            if surf.is_mirror:
                n = previous  # D4: the medium before the mirror, positive
            elif surf.kind == "COORDBRK":
                n = previous  # a coordinate break keeps the medium, as in Zemax (lead decision, R2 Q1)
            elif surf.glass_name is None:
                n = 1.0
            else:
                fields: tuple[str, ...] = ()
                if surf.model_glass is not None:
                    nd, vd = surf.model_glass
                    fields = (surf.glass_name, "0", "0", repr(nd), repr(vd))
                key = (surf.glass_name, tuple(system.gcat), surf.model_glass)
                res = self._cache.get(key)
                if res is None:
                    res = self._cache[key] = self.resolve(
                        surf.glass_name,
                        gcat=system.gcat,
                        glas_fields=fields,
                        surface_index=surf.index,
                    )
                n = self.index(res, wl_um)
            out.append(n)
            previous = n
        return tuple(out)


def _record(path: Path, row: object) -> GlassRecord:
    if not isinstance(row, dict) or not isinstance(row.get("record"), dict):
        raise ValueError(f"{path}: 항목은 {{'record': ..., 'provenance': ...}} 형태여야 한다")
    d = row["record"]
    return GlassRecord(
        **{
            **d,
            "coefficients": tuple(d["coefficients"]),
            "wl_range_um": tuple(d["wl_range_um"]),
            "tabulated": tuple(tuple(p) for p in d.get("tabulated", ())),
        }
    )


def _load_records(parts_dir: Path) -> list[GlassRecord]:
    records: list[GlassRecord] = []
    for path in sorted(parts_dir.glob("*.json")):
        records.extend(_record(path, row) for row in json.loads(path.read_text(encoding="utf-8")))
    return records


def _load_glass_db(path: Path) -> tuple[list[GlassRecord], list[GlassRecord]]:
    """``glass_db.json`` (scripts/build_glass_db.py) split into (catalog records, supplement records)."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    unknown = sorted({str(r.get("origin")) for r in rows if r.get("origin", "parts") not in ("parts", "supplement")})
    if unknown:
        raise ValueError(f"{path}: 알 수 없는 origin {unknown} (parts 또는 supplement 만 허용)")
    records = [_record(path, r) for r in rows if r.get("origin", "parts") == "parts"]
    supplement = [_record(path, r) for r in rows if r.get("origin") == "supplement"]
    return records, supplement


def _load_supplement(root: Path) -> list[GlassRecord]:
    """Resolved ``entries`` of ``supplement.yaml``; ``unresolved`` rows are skipped."""
    path = root / "supplement.yaml"
    if not path.exists():
        return []
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        GlassRecord(
            name=e["name"],
            catalog=e["catalog"],
            db_path=e["db_path"],
            formula=e["formula"],
            coefficients=tuple(float(c) for c in e["coefficients"]),
            wl_range_um=(float(e["wl_range_um"][0]), float(e["wl_range_um"][1])),
            tabulated=tuple((float(w), float(n)) for w, n in e.get("tabulated", ())),
            birefringent=bool(e.get("birefringent", False)),
        )
        for e in doc.get("entries", ())
    ]


def default_glass_provider(data_dir: Path | None = None) -> GlassProvider:
    """Provider over ``data/glass/glass_db.json`` (the built DB) and ``data/glass/aliases.toml``.

    Without ``glass_db.json`` (e.g. a hand-made test directory) it reads ``parts/*.json`` and
    ``supplement.yaml`` directly; ``build_glass_db.py --check`` keeps the two sources identical."""
    from optray.config import repo_root

    root = data_dir if data_dir is not None else repo_root() / "data" / "glass"
    aliases: list[AliasEntry] = []
    alias_file = root / "aliases.toml"
    if alias_file.exists():
        data = tomllib.loads(alias_file.read_text(encoding="utf-8"))
        for row in data.get("alias", ()):
            aliases.append(AliasEntry(**row))
    db = root / "glass_db.json"
    if db.exists():
        records, supplement = _load_glass_db(db)
        return GlassCatalog(lambda: records, aliases, supplement=supplement)
    return GlassCatalog(lambda: _load_records(root / "parts"), aliases, supplement=_load_supplement(root))
