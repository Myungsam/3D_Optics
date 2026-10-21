"""ZMX file -> :class:`LoadResult` (D2, plan §3.1/§3.2, M1, AC-1/2/3/6). ``load_zmx`` never raises.

Pipeline: ``decode`` (EC03 -> ZIP -> BOM) -> ``lex`` -> ``parse_header`` -> per SURF block a TYPE
check for every block, then ``<kind>.parse_kind`` + ``standard.parse_common`` +
``coordbrk_scbd.parse_decenters`` -> :class:`Surface` (every field explicit, F-geom-2) ->
glass resolution -> ``build_system``. Any :class:`UnsupportedZmx` becomes a failed result whose
message is the contract template (D17); inside a ZIP it is wrapped as ``ZIP_INNER`` (D6).

Loader-side checks that need the whole system (the single-block parsers keep stored values):
non-zero PARM on an index the kind does not use (``PARM_IGNORED_WARNING``, F-geom-4), stored
pickups recomputed within ``PICKUP_TOLERANCE`` (§3.2), unresolved glass (``GLASS_UNRESOLVED``,
plan §2.3(d) step 8) and the NAME focal length against the paraxial EFL at the primary
wavelength (``NAME_MISMATCH_WARNING``, contract v1.3).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from optray.contracts.glass_types import GlassProvider
from optray.contracts.zmx_types import (
    NAME_MISMATCH_WARN_REL,
    NAME_MISMATCH_WARNING,
    PARM_IGNORED_WARNING,
    PARM_INDICES_USED,
    PICKUP_MISMATCH_WARNING,
    PICKUP_TOLERANCE,
    REJECT_MESSAGES,
    ZIP_INNER_USED_WARNING,
    ZIP_MAGIC,
    ZIP_MULTIPLE_INNER_WARNING,
    ZMX_SURFACE_KINDS,
    LensSystem,
    LoadResult,
    RejectReason,
    Surface,
    SurfaceBlock,
    SurfaceGeometry,
    UnsupportedZmx,
    ZmxHeader,
    build_system,
    parse_number,
)
from optray.zmx import nominal
from optray.zmx.decode import decode, zip_zmx_members
from optray.zmx.lexer import lex
from optray.zmx.parser import parse_header
from optray.zmx.surfaces import coordbrk_scbd, evenasph, oddasphe, standard, toroidal

CURV_PICKUP_SOLVE = "4"
"""``CURV value 4 <from> <scale> <offset> ""``: curvature pickup solve (archive: 19 lines, all reproduce)."""

_KIND_PARSERS: dict[str, Callable[[SurfaceBlock], SurfaceGeometry]] = {
    "STANDARD": standard.parse_kind,
    "EVENASPH": evenasph.parse_kind,
    "ODDASPHE": oddasphe.parse_kind,
    "TOROIDAL": toroidal.parse_kind,
    "COORDBRK": coordbrk_scbd.parse_kind,
}


@lru_cache(maxsize=1)
def _default_glass() -> GlassProvider:
    from optray.glass.catalog import default_glass_provider

    return default_glass_provider()


def _reject(reason: RejectReason, surface_index: int | None = None, **fmt: object) -> UnsupportedZmx:
    return UnsupportedZmx(reason, REJECT_MESSAGES[reason].format(**fmt), surface_index)


def _failed(exc: UnsupportedZmx) -> LoadResult:
    return LoadResult(ok=False, system=None, message=exc.message, reason=exc.reason)


def _detail(exc: BaseException) -> str:
    """``IO_ERROR`` / ``INTERNAL_ERROR`` detail (v1.4): exception class and message on one line."""
    return " ".join(f"{type(exc).__name__}: {exc}".split())


def _kind_of(block: SurfaceBlock) -> str:
    """Upper-cased TYPE (no TYPE line = STANDARD); unsupported kinds reject with the name as written."""
    tok = next((t for t in block.tokens if t.keyword == "TYPE"), None)
    if tok is None:
        return "STANDARD"
    written = tok.fields[0] if tok.fields else ""
    if written.upper() not in ZMX_SURFACE_KINDS:
        raise _reject(RejectReason.UNSUPPORTED_TYPE, block.index, type_name=written, surf=block.index)
    return written.upper()


def _surface(block: SurfaceBlock, kind: str, warnings: list[str]) -> Surface:
    geometry = _KIND_PARSERS[kind](block)
    common = standard.parse_common(block)
    before, after = coordbrk_scbd.parse_decenters(block)
    warnings.extend(common.warnings)
    used = PARM_INDICES_USED[geometry.kind]
    warnings.extend(
        PARM_IGNORED_WARNING.format(i=i, n=block.index) for i, v in geometry.parm if v != 0.0 and i not in used
    )
    return Surface(
        index=block.index,
        kind=geometry.kind,
        curv=geometry.curv,
        conic=geometry.conic,
        parm=geometry.parm,
        xdat=geometry.xdat,
        thickness=common.thickness,
        glass_name=common.glass_name,
        is_mirror=common.is_mirror,
        model_glass=common.model_glass,
        semi_diameter=common.semi_diameter,
        semi_diameter_auto=common.semi_diameter_auto,
        apertures=common.apertures,
        before=before,
        after=after,
        is_stop=common.is_stop,
    )


def _pickup_warnings(blocks: tuple[SurfaceBlock, ...], surfaces: dict[int, Surface]) -> list[str]:
    """Recompute stored pickups: CURV solve 4, PKUP (conic), PZUP (thickness), PPAR (parameter).

    Each is ``scale * value(from) + offset`` (``PPAR i from scale offset col``: col 0 = same
    index). A pickup line that cannot be read or names a missing surface is skipped: the stored
    value is what the loader uses either way.
    """
    out: list[str] = []
    for block in blocks:
        target = surfaces[block.index]
        for tok in block.tokens:
            f = tok.fields
            try:
                if tok.keyword == "CURV" and len(f) >= 4 and f[1] == CURV_PICKUP_SOLVE:
                    src, scale = surfaces[int(parse_number(f[2]))], parse_number(f[3])
                    offset = parse_number(f[4]) if len(f) > 4 and not f[4].startswith('"') else 0.0
                    what, stored, computed = "CURV", target.curv, scale * src.curv + offset
                elif tok.keyword == "PKUP":
                    src, scale, offset = surfaces[int(parse_number(f[0]))], parse_number(f[1]), parse_number(f[2])
                    what, stored, computed = "CONI", target.conic, scale * src.conic + offset
                elif tok.keyword == "PZUP":
                    src, scale, offset = surfaces[int(parse_number(f[0]))], parse_number(f[1]), parse_number(f[2])
                    what, stored, computed = "DISZ", target.thickness, scale * src.thickness + offset
                elif tok.keyword == "PPAR":
                    i, src = int(parse_number(f[0])), surfaces[int(parse_number(f[1]))]
                    scale, offset = parse_number(f[2]), parse_number(f[3])
                    col = int(parse_number(f[4])) if len(f) > 4 else 0
                    what = f"PARM {i}"
                    stored = dict(target.parm).get(i, 0.0)
                    computed = scale * dict(src.parm).get(col or i, 0.0) + offset
                else:
                    continue
            except (IndexError, KeyError, ValueError, OverflowError):
                continue
            if not abs(stored - computed) <= PICKUP_TOLERANCE:
                out.append(
                    PICKUP_MISMATCH_WARNING.format(what=what, surf=block.index, stored=stored, computed=computed)
                )
    return out


def _glass_warnings(
    blocks: tuple[SurfaceBlock, ...], surfaces: dict[int, Surface], header: ZmxHeader, glass: GlassProvider
) -> list[str]:
    """Resolve every non-mirror glass (D4: MIRROR is never resolved); unresolved -> GLASS_UNRESOLVED."""
    out: list[str] = []
    for block in blocks:
        surf = surfaces[block.index]
        if surf.glass_name is None:
            continue
        tok = next((t for t in reversed(block.tokens) if t.keyword == "GLAS"), None)
        fields = tuple(x.strip('"') for x in tok.fields) if tok is not None else ()
        res = glass.resolve(surf.glass_name, gcat=header.gcat, glas_fields=fields, surface_index=surf.index)
        if res.match_type == "missing":
            raise _reject(RejectReason.GLASS_UNRESOLVED, surf.index, name=surf.glass_name, surf=surf.index)
        out.extend(res.warnings)
    return out


def _name_mismatch(system: LensSystem, glass: GlassProvider) -> str | None:
    """NAME f vs paraxial EFL at the primary wavelength (v1.3); None when NAME has no f or the
    EFL cannot be computed (glass range, no elements, afocal, COORDBRK geometry, ...).

    The contract rule is applied here rather than through ``nominal.check_name_mismatch``, which
    also emits a Python ``NameMismatchWarning``: the loader reports through ``LoadResult.warnings``
    only, and silencing that warning with ``warnings.catch_warnings`` is not thread-safe (the
    scheduler loads lenses on worker threads)."""
    stated = nominal.parse_name_focal_length(system.name)
    if stated is None:
        return None
    from optray.paraxial.cardinal import cardinal_points

    try:
        efl = cardinal_points(system, system.wavelengths_um[system.primary_wl_index], glass, "y").efl_mm
    except Exception:  # noqa: BLE001 - "skip if the EFL cannot be computed" (lane row, v1.3)
        return None
    if not math.isfinite(efl) or efl == 0.0:
        return None
    rel = abs(abs(stated) - abs(efl)) / abs(efl)
    if rel <= NAME_MISMATCH_WARN_REL:
        return None
    return NAME_MISMATCH_WARNING.format(stated=stated, efl=efl, rel=rel)


def _load(data: bytes, path: Path, glass: GlassProvider) -> LoadResult:
    decoded = decode(data, path)
    warnings: list[str] = []
    if decoded.container == "zip":
        warnings.append(ZIP_INNER_USED_WARNING.format(inner_name=decoded.inner_name))
        if len(zip_zmx_members(data)) > 1:
            warnings.append(ZIP_MULTIPLE_INNER_WARNING.format(inner=decoded.inner_name))

    doc = lex(decoded)
    header = parse_header(doc)
    warnings.extend(header.warnings)
    kinds = [_kind_of(b) for b in doc.surfaces]  # TYPE rejects first, whatever else a block holds
    surfaces = {b.index: _surface(b, kind, warnings) for b, kind in zip(doc.surfaces, kinds, strict=True)}
    if list(surfaces) != list(range(len(doc.surfaces))):
        bad = next(b for i, b in enumerate(doc.surfaces) if b.index != i)
        raise _reject(RejectReason.MALFORMED, line=bad.start_line)
    warnings.extend(_pickup_warnings(doc.surfaces, surfaces))
    warnings.extend(_glass_warnings(doc.surfaces, surfaces, header, glass))
    try:
        system = build_system(
            tuple(surfaces.values()),
            name=header.name,
            note=header.note,
            wavelengths_um=header.wavelengths_um,
            primary_wl_index=header.primary_wl_index,
            enpd_mm=header.enpd_mm,
            gcat=header.gcat,
            vers=header.vers,
            source_path=path,
            encoding=decoded.encoding,
        )
    except ValueError:  # several STOP lines, or a stop outside the surfaces
        raise _reject(RejectReason.MALFORMED, line=doc.surfaces[0].start_line) from None
    mismatch = _name_mismatch(system, glass)
    if mismatch is not None:
        warnings.append(mismatch)
    return LoadResult(ok=True, system=system, message="", warnings=tuple(dict.fromkeys(warnings)))


def load_zmx(path: Path, *, glass: GlassProvider | None = None) -> LoadResult:
    """``LoadZmxFn`` (D2). Never raises: every failure is ``LoadResult(ok=False, reason=...,
    message=REJECT_MESSAGES[reason].format(...))``.

    ``glass`` defaults to the process-wide ``default_glass_provider()``; tests inject their own.
    A file that cannot be read (missing, a directory, no permission) is ``IO_ERROR``; any other
    unexpected exception is ``INTERNAL_ERROR`` (v1.4).
    """
    is_zip = False
    try:
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            return _failed(_reject(RejectReason.IO_ERROR, detail=_detail(exc)))
        is_zip = data[:2] == ZIP_MAGIC
        return _load(data, path, glass if glass is not None else _default_glass())
    except UnsupportedZmx as exc:
        if is_zip and exc.reason != RejectReason.ZIP_NO_ZMX:
            detail = exc.message.removeprefix("미지원: ")
            return _failed(_reject(RejectReason.ZIP_INNER, exc.surface_index, detail=detail))
        return _failed(exc)
    except Exception as exc:  # noqa: BLE001 - load_zmx never raises (LoadZmxFn)
        return _failed(_reject(RejectReason.INTERNAL_ERROR, detail=_detail(exc)))
