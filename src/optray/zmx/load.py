"""ZMX file -> :class:`LoadResult` (D2, plan §3.1/§3.2, M1, AC-1/2/3/6). ``load_zmx`` never raises.

Pipeline: ``decode`` (EC03 -> ZIP -> BOM) -> ``lex`` -> ``parse_header`` -> per SURF block a TYPE
check for every block, then ``<kind>.parse_kind`` + ``standard.parse_common`` +
``coordbrk_scbd.parse_decenters`` -> :class:`Surface` (every field explicit, F-geom-2) ->
glass resolution -> ``build_system``. Any :class:`UnsupportedZmx` becomes a failed result whose
message is the contract template (D17); inside a ZIP it is wrapped as ``ZIP_INNER`` (D6).

Loader-side checks that need the whole system (the single-block parsers keep stored values):
GLAS pickups (``GLAS <name> 2 <from>`` takes the medium of SURF ``from``), non-zero PARM on an
index the kind does not use (``PARM_IGNORED_WARNING``, F-geom-4), stored pickups recomputed
within ``PICKUP_TOLERANCE`` (§3.2), unresolved glass (``GLASS_UNRESOLVED``,
plan §2.3(d) step 8) and the NAME focal length against the paraxial EFL at the primary
wavelength (``NAME_MISMATCH_WARNING``, contract v1.3).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from optray.contracts.glass_types import GlassProvider, GlassRangeError
from optray.contracts.zmx_types import (
    AIR_MEDIUM_NAME,
    BLANK_GLASS,
    GLAS_PICKUP_MISMATCH_WARNING,
    MIRROR_GLASS,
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
from optray.util.paths import long_path
from optray.zmx import nominal
from optray.zmx.decode import decode, zip_zmx_members
from optray.zmx.lexer import lex
from optray.zmx.parser import parse_header
from optray.zmx.surfaces import coordbrk_scbd, evenasph, oddasphe, standard, toroidal
from optray.zmx.surfaces.standard import GLAS_PICKUP_SOLVE

CURV_PICKUP_SOLVE = "4"
"""``CURV value 4 <from> <scale> <offset> ""``: curvature pickup solve (archive: 19 lines, all reproduce)."""
# contract v1.6 (CCR fix-i2-load): template and air name live in zmx_types
AIR_MEDIUM = AIR_MEDIUM_NAME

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
    if not tok.fields:
        raise _reject(RejectReason.MALFORMED, block.index, line=tok.line_no)
    written = tok.fields[0]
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
            if stored == computed or abs(stored - computed) <= PICKUP_TOLERANCE or math.isnan(computed):
                continue  # inf == inf is consistent; 0 * inf is NaN and cannot be checked
            out.append(PICKUP_MISMATCH_WARNING.format(what=what, surf=block.index, stored=stored, computed=computed))
    return out


def _medium_name(surf: Surface) -> str:
    return MIRROR_GLASS if surf.is_mirror else surf.glass_name or AIR_MEDIUM


def _glass_pickups(blocks: tuple[SurfaceBlock, ...], surfaces: dict[int, Surface]) -> list[str]:
    """``GLAS <name> 2 <from>``: the surface takes the medium (glass name, model glass, mirror) of
    SURF ``from``, following chains of pickups; air when that surface has no glass. A missing or
    unreadable source and a cycle are ``MALFORMED`` at the GLAS line. ``surfaces`` is updated in
    place; a warning when the written name differs from the picked-up medium."""
    picks: dict[int, tuple[int, int]] = {}  # surface -> (source surface, GLAS line)
    for block in blocks:
        tok = next((t for t in reversed(block.tokens) if t.keyword == "GLAS"), None)
        if tok is None or len(tok.fields) < 2 or tok.fields[1] != GLAS_PICKUP_SOLVE:
            continue
        try:
            src = int(parse_number(tok.fields[2]))
        except (IndexError, ValueError, OverflowError):
            raise _reject(RejectReason.MALFORMED, block.index, line=tok.line_no) from None
        if src not in surfaces:
            raise _reject(RejectReason.MALFORMED, block.index, line=tok.line_no)
        picks[block.index] = (src, tok.line_no)

    out: list[str] = []
    written = {i: _medium_name(surfaces[i]) for i in picks}
    for i, (_, line) in picks.items():
        seen, j = {i}, picks[i][0]
        # follow pickups, and step back over a COORDBRK source: a COORDBRK keeps the medium before it
        while j in picks or (surfaces[j].kind == "COORDBRK" and j - 1 in surfaces):
            j = picks[j][0] if j in picks else j - 1
            if j in seen:
                raise _reject(RejectReason.MALFORMED, i, line=line)
            seen.add(j)
        src = surfaces[j]
        surfaces[i] = dataclasses.replace(
            surfaces[i], glass_name=src.glass_name, is_mirror=src.is_mirror, model_glass=src.model_glass
        )
        computed = _medium_name(src)
        # Zemax writes ___BLANK for a pickup of air: that is agreement, not a mismatch
        blank_air = written[i].upper() == BLANK_GLASS and computed == AIR_MEDIUM
        if written[i].upper() != computed.upper() and not blank_air:
            out.append(GLAS_PICKUP_MISMATCH_WARNING.format(surf=i, stored=written[i], computed=computed))
    return out


def surface_glas_fields(surf: Surface) -> tuple[str, ...]:
    """``glas_fields`` for resolving ``surf``: the model nd/vd only, as ``GlassCatalog.indices``
    passes them, so the loader check, the batch report and the tracer resolve alike."""
    if surf.model_glass is None:
        return ()
    nd, vd = surf.model_glass
    return (str(surf.glass_name), "0", "0", repr(nd), repr(vd))


def _glass_warnings(surfaces: dict[int, Surface], header: ZmxHeader, glass: GlassProvider) -> list[str]:
    """Resolve every non-mirror glass (D4: MIRROR is never resolved); unresolved -> GLASS_UNRESOLVED."""
    out: list[str] = []
    for surf in surfaces.values():
        if surf.glass_name is None:
            continue
        fields = surface_glas_fields(surf)
        res = glass.resolve(surf.glass_name, gcat=header.gcat, glas_fields=fields, surface_index=surf.index)
        if res.match_type == "missing":
            raise _reject(RejectReason.GLASS_UNRESOLVED, surf.index, name=surf.glass_name, surf=surf.index)
        out.extend(res.warnings)
    return out


def _name_mismatch(system: LensSystem, glass: GlassProvider) -> str | None:
    """NAME f vs paraxial EFL at the primary wavelength (v1.3, ``nominal.name_mismatch_message``);
    None when NAME has no f or the EFL cannot be computed (glass range, no elements, afocal,
    infinite thickness, ...). Any other error is a bug and reaches ``INTERNAL_ERROR``.

    ``nominal.check_name_mismatch`` is not used: it also emits a Python ``NameMismatchWarning``,
    the loader reports through ``LoadResult.warnings`` only, and silencing that warning with
    ``warnings.catch_warnings`` is not thread-safe (the scheduler loads lenses on worker threads)."""
    if nominal.parse_name_focal_length(system.name) is None:
        return None
    from optray.paraxial.cardinal import cardinal_points

    try:
        efl = cardinal_points(system, system.wavelengths_um[system.primary_wl_index], glass, "y").efl_mm
    except (GlassRangeError, ValueError, ArithmeticError, IndexError):  # "skip if the EFL cannot be computed"
        return None
    return nominal.name_mismatch_message(system.name, efl)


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
    warnings.extend(_glass_pickups(doc.surfaces, surfaces))
    warnings.extend(_pickup_warnings(doc.surfaces, surfaces))
    warnings.extend(_glass_warnings(surfaces, header, glass))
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
            data = long_path(path).read_bytes()  # deep vendor parts may pass MAX_PATH (W7 core L5)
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
