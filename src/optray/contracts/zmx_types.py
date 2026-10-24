"""ZMX lens model, lexer tokens, parser stage types and rejection codes (contract v1).

Implements plan §3.1 (``optray/contracts/zmx_types.py`` block), §3.2 (surface
keyword whitelist, block boundaries), F2/F4/F6/F12/F13/F14, the AC-2 rejection
messages, and I0 decisions D1, D4–D7, D13, D17, D20, F-lexer-1..12 and
F-geom-2..4. Plan §3 RC-2: this module is the only definition site of these
types; implementations (``optray.zmx.*``) import from here.

Conventions
-----------
- Units: all lengths are mm, wavelengths are µm; ``CURV`` is 1/R in mm⁻¹. Only
  ``UNIT MM`` (or no UNIT line) is accepted (D13); nothing is converted.
- ``Surface.index`` is the ZMX ``SURF n`` number; surface 0 is the object
  surface. ``thickness`` may be ``math.inf`` (``DISZ INFINITY``).
- Every field is hashable (tuples, never dicts), so ``LensSystem`` supports
  ``==`` and ``hash()`` (AC-3, AC-22). ``source_path`` and ``encoding`` are
  excluded from comparison and hashing (AC-3).
- Messages use ASCII half-width parentheses and spaces. The only non-ASCII
  punctuation is U+2014 (ZIP_INNER), U+2013 and U+00B5 (glass range) (D17).

Load pipeline (stage owners)
----------------------------
``decode`` (EC03 -> ZIP -> BOM) -> ``lex`` (:class:`ZmxDocument`) ->
:class:`HeaderParseFn` (``zmx/parser.py``) + per block
:class:`SurfaceKindParseFn` (``zmx/surfaces/<kind>.parse_kind``),
:class:`CommonSurfaceParseFn` (``zmx/surfaces/standard.parse_common``, W1 registry C3) and
:class:`DecenterParseFn` (``zmx/surfaces/coordbrk_scbd.py``) ->
``zmx/load.py`` assembles :class:`Surface`/:class:`LensSystem`. Stages raise
:class:`UnsupportedZmx`; ``load_zmx`` turns it into a failed :class:`LoadResult`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol

# --- Surface kinds -----------------------------------------------------------

SurfaceKind = Literal["STANDARD", "EVENASPH", "ODDASPHE", "COORDBRK", "TOROIDAL", "PARAXIAL"]
"""Surface ``TYPE``. ``PARAXIAL`` is internal only: the loader never produces it;
only :func:`build_system` does (plan §3, AC-8/9/13/14/15). A ``SURF`` without a
``TYPE`` line is ``STANDARD``. ``GLAS MIRROR`` is not a kind: it sets
``Surface.is_mirror`` on any kind (D4)."""

ZMX_SURFACE_KINDS: tuple[str, ...] = ("STANDARD", "EVENASPH", "ODDASPHE", "COORDBRK", "TOROIDAL")
"""Kinds the loader accepts from a file. Anything else -> ``RejectReason.UNSUPPORTED_TYPE``."""

INTERNAL_SURFACE_KINDS: tuple[str, ...] = ("PARAXIAL",)

PARM_INDICES_USED: MappingProxyType[str, tuple[int, ...]] = MappingProxyType(
    {
        "STANDARD": (),
        "EVENASPH": tuple(range(1, 9)),  # r², r⁴, …, r¹⁶
        "ODDASPHE": tuple(range(1, 9)),  # r¹, r², …, r⁸
        "TOROIDAL": tuple(range(1, 9)),  # 1 = rotation radius (must be 0, D7), 2–8 = y², y⁴, … y¹⁴
        "COORDBRK": tuple(range(1, 7)),  # dx, dy, tx, ty, tz, order
        "PARAXIAL": (1,),  # focal length
    }
)
"""PARM indices each kind reads (F-geom-4). A non-zero PARM elsewhere (including PARM 0)
-> ``PARM_IGNORED_WARNING``, never a reject."""

PARAXIAL_FOCAL_PARM = 1
"""For ``kind == "PARAXIAL"``, ``parm`` entry ``(PARAXIAL_FOCAL_PARM, f_mm)`` holds the focal length (D1)."""

MIRROR_GLASS = "MIRROR"
BLANK_GLASS = "___BLANK"
"""``GLAS ___BLANK 1 0 nd vd``: model glass from fields 4 and 5 (plan §2.3(d) step 2)."""

MODEL_GLASS_PLACEHOLDER_ND_VD: tuple[float, float] = (1.5, 40.0)
"""GLAS-line nd/vd fallback is used only if nd > 1, vd > 0 and (nd, vd) != this default (§2.3(d))."""

PICKUP_TOLERANCE = 1e-9
"""Recomputed pickup values must match the stored value within this (§3.2); otherwise warn."""

# --- §3.2 keyword whitelist ---------------------------------------------------

SURFACE_KEYWORDS_GEOMETRY: frozenset[str] = frozenset(
    {"TYPE", "CURV", "CONI", "PARM", "XDAT", "DISZ", "GLAS", "STOP", "SCBD", "SCAD"}
)
SURFACE_KEYWORDS_APERTURE: frozenset[str] = frozenset({"DIAM", "CLAP", "FLAP", "SQAP", "ELAP", "OBSC", "OBDC"})
SURFACE_KEYWORDS_STORED_SOLVE: frozenset[str] = frozenset({"PKUP", "PZUP", "PPAR", "EDGE", "VPAR", "VDSZ", "TOLE"})
"""Solve/pickup keywords whose value is already stored: use the stored value."""
SURFACE_KEYWORDS_IGNORED: frozenset[str] = frozenset(
    {"COMM", "COAT", "HIDE", "MIRR", "POPS", "SLAB", "FIMP", "MEMA", "OEMA", "MAZH", "SSID"}
)
SURFACE_KEYWORDS_ALL: frozenset[str] = (
    SURFACE_KEYWORDS_GEOMETRY | SURFACE_KEYWORDS_APERTURE | SURFACE_KEYWORDS_STORED_SOLVE | SURFACE_KEYWORDS_IGNORED
)
"""Any other keyword inside a surface block: reject if any numeric field is non-zero, else warn."""

LEGACY_BLOCK_TERMINATORS: frozenset[str] = frozenset({"BLNK", "TOL", "MNUM", "MOFF", "CONF"})
"""Legacy files (F4) end a surface block at the next ``SURF``, at one of these keywords, or at
end of file. ``TOLE`` is never a terminator (D5: it only occurs as an indented surface line).
New-format files end a block at the first non-indented line."""

# --- SCBD/SCAD (F13, R6) -------------------------------------------------------

SCBD_REQUIRED_F0 = 1
SCBD_ALLOWED_ORDER: tuple[int, ...] = (0, 1)
SCBD_REQUIRED_F2 = 0
"""``SCBD <f0> <order> <f2> <dx> <dy> <tx> <ty> <tz>``. Any other flag value ->
``RejectReason.SCBD_FLAGS``."""

# --- Container detection (F2, AC-2) --------------------------------------------

ZOS_BINARY_MAGIC = b"\xec\x03\x00\x00"
"""First 4 bytes of the undocumented ZOS-family binary archives. Checked before BOM detection."""
ZIP_MAGIC = b"PK"


# --- Rejection and warnings ------------------------------------------------------


class RejectReason(StrEnum):
    """Machine-readable reason for a load rejection (AC-1 batch columns, AC-2)."""

    ZOS_BINARY = "zos_binary"
    UNKNOWN_BINARY = "unknown_binary"
    ZIP_NO_ZMX = "zip_no_zmx"
    ZIP_INNER = "zip_inner"
    MODE_NSC = "mode_nsc"
    UNSUPPORTED_UNIT = "unsupported_unit"
    UNSUPPORTED_TYPE = "unsupported_type"
    UNSUPPORTED_KEYWORD = "unsupported_keyword"
    SCBD_FLAGS = "scbd_flags"
    TOROIDAL_PARAM = "toroidal_param"
    NO_SURFACES = "no_surfaces"
    GLASS_UNRESOLVED = "glass_unresolved"
    MALFORMED = "malformed"
    IO_ERROR = "io_error"  # v1.4: file missing / unreadable (CCR zmx-load 2)
    INTERNAL_ERROR = "internal_error"  # v1.4: unexpected exception inside load_zmx (never raised)


REJECT_MESSAGES: MappingProxyType[RejectReason, str] = MappingProxyType(
    {
        RejectReason.ZOS_BINARY: "미지원: 바이너리 ZOS 계열 컨테이너 (텍스트 ZMX 아님)",
        RejectReason.UNKNOWN_BINARY: "미지원: 이진/알 수 없는 ZMX 형식 (헤더 {header_hex})",
        RejectReason.ZIP_NO_ZMX: "미지원: ZIP 컨테이너 (렌즈 ZMX 없음)",
        RejectReason.ZIP_INNER: "미지원: ZIP 내부 ZMX — {detail}",
        RejectReason.MODE_NSC: "미지원: MODE NSC",
        RejectReason.UNSUPPORTED_UNIT: "미지원: UNIT {unit}",
        RejectReason.UNSUPPORTED_TYPE: "미지원: TYPE {type_name} (SURF {surf})",
        RejectReason.UNSUPPORTED_KEYWORD: "미지원: 키워드 {keyword} (SURF {surf})",
        RejectReason.SCBD_FLAGS: "미지원: SCBD 플래그 (SURF {surf})",
        RejectReason.TOROIDAL_PARAM: "미지원: TOROIDAL {what} (SURF {surf})",
        RejectReason.NO_SURFACES: "미지원: SURF 없음",
        RejectReason.GLASS_UNRESOLVED: "유리 미해결: {name} (SURF {surf})",
        RejectReason.MALFORMED: "미지원: 형식 오류 (줄 {line})",
        RejectReason.IO_ERROR: "파일 읽기 실패: {detail}",
        RejectReason.INTERNAL_ERROR: "내부 오류: {detail}",
    }
)
"""``str.format`` templates; AC tests compare with ``==``/``re.fullmatch`` (D17).
- ``UNKNOWN_BINARY``: ``header_hex = data[:4].hex().upper()`` (8 characters).
- ``ZIP_INNER``: ``detail`` is the inner file's message without the ``미지원: `` prefix (D6).
- ``TOROIDAL_PARAM``: ``what`` is ``"Zernike 항"`` (XDAT 1 > 0 and a non-zero XDAT
  coefficient) or ``"회전 반경"`` (PARM 1 != 0) (D7).
- ``MALFORMED``: a number that :func:`parse_number` rejects; ``line`` is the 1-based line.
- v1.4 ``IO_ERROR`` / ``INTERNAL_ERROR``: ``detail`` is the exception class and message (one line).
  Only ``MODE_NSC`` … ``MALFORMED`` and ``ZOS_BINARY`` … ``ZIP_INNER`` start with ``미지원:``;
  ``GLASS_UNRESOLVED``, ``IO_ERROR`` and ``INTERNAL_ERROR`` do not."""

ZIP_INNER_USED_WARNING = "ZIP 내부 ZMX 사용: {inner_name}"
"""D6: a ZIP whose inner ``.zmx`` (case-insensitive; first by sorted name) loads gives ok=True plus this."""
ZIP_MULTIPLE_INNER_WARNING = "ZIP 내부 ZMX 여러 개: {inner} 사용 (첫 번째, 이름순)"
"""D6: several inner ``.zmx`` files; ``inner`` is the one used, the first in case-insensitive name order."""
MULTI_CONFIG_WARNING = "다중 구성 파일: 저장된 구성만 사용"
"""F-lexer-9: trailer ``MNUM n`` with n > 1. Only the stored SURF blocks are used; not a reject."""
PARM_IGNORED_WARNING = "무시: PARM {i} (SURF {n})"
"""F-geom-4: non-zero PARM on an index the kind does not use."""
NAME_MISMATCH_WARNING = "NAME 초점거리 불일치: NAME f = {stated:g} mm, 계산 EFL = {efl:g} mm ({rel:.1%})"
"""v1.3 (AC-6): NAME states a focal length whose magnitude differs from the paraxial EFL at the
primary wavelength by more than ``NAME_MISMATCH_WARN_REL``. ``load_zmx`` appends it to
``LoadResult.warnings`` (ok stays True). No warning when NAME has no f, or the EFL is 0 or non-finite.
Fields: ``stated`` = NAME f as written (signed), ``efl`` = computed EFL (signed),
``rel = abs(abs(stated) - abs(efl)) / abs(efl)`` (relative to the computed EFL)."""
NAME_MISMATCH_WARN_REL = 0.05
"""v1.3: runtime default for the NAME check; equals ``[ac06].name_mismatch_warn_rel``."""
PICKUP_MISMATCH_WARNING = "픽업 불일치: {what} (SURF {surf}) 저장값 {stored:g}, 재계산 {computed:g}"
"""v1.4 (CCR zmx-load 1): stored pickup/solve value differs from scale*source+offset by more than
PICKUP_TOLERANCE. ``what`` is ``CURV``, ``CONI``, ``DISZ`` or ``PARM {i}``. Warning only (ok stays True)."""
GLAS_PICKUP_MISMATCH_WARNING = "픽업 불일치: GLAS (SURF {surf}) 저장값 {stored}, 재계산 {computed}"
"""v1.6 (CCR fix-i2-load): ``GLAS <name> 2 <from>`` is a medium pickup; the surface takes the medium of SURF
``from`` (chains followed; a missing or unreadable source or a cycle is MALFORMED at the GLAS line). This
warning fires when the written name differs from the picked-up medium (``stored``/``computed`` are names;
air is ``AIR_MEDIUM_NAME``, a mirror ``MIRROR``)."""
AIR_MEDIUM_NAME = "공기"


class UnsupportedZmx(Exception):
    """Raised inside the loader pipeline; :class:`LoadZmxFn` converts it to a failed
    :class:`LoadResult` (``load_zmx`` never raises)."""

    def __init__(self, reason: RejectReason, message: str, surface_index: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.surface_index = surface_index


# --- Numbers --------------------------------------------------------------------

_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_INFINITY = re.compile(r"([+-]?)(?:INFINITY|INF)", re.IGNORECASE)


def parse_number(s: str) -> float:
    """Parse one ZMX numeric field (F-lexer-1).

    Surrounding double quotes are stripped; ``INFINITY``/``INF`` (any case, optional sign)
    is ±inf; a Fortran ``D``/``d`` exponent is read as ``E``. Anything else (including an
    empty string and ``nan``) raises ``ValueError``, which the loader maps to ``MALFORMED``.
    """
    text = s.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    inf = _INFINITY.fullmatch(text)
    if inf:
        return -math.inf if inf.group(1) == "-" else math.inf
    text = text.replace("D", "E").replace("d", "e")
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"not a ZMX number: {s!r}")
    return float(text)


# --- Decoding and lexing ------------------------------------------------------


@dataclass(frozen=True)
class DecodedText:
    """Output of ``zmx/decode.py`` (order: EC03 -> ZIP -> BOM). Decoding uses
    ``errors="replace"``, so U+FFFD may appear (F-lexer-12)."""

    text: str
    encoding: str  # e.g. "utf-16-le-bom", "utf-8-bom", "utf-8", "ascii"
    container: Literal["plain", "zip"] = "plain"
    inner_name: str | None = None  # member name when container == "zip"


@dataclass(frozen=True)
class Token:
    """One ZMX line: upper-cased keyword (F4: case-insensitive) plus raw fields.

    ``fields`` are whitespace-split and kept verbatim, quoted fields with their quotes,
    including empty ``""`` fields (CURV, DIAM, MEMA, OEMA end with one). ``text`` is the rest
    of the line after the keyword, verbatim but stripped (NAME, NOTE, COMM).
    """

    keyword: str
    fields: tuple[str, ...]
    line_no: int  # 1-based line in the decoded text
    indented: bool  # new format: indented lines belong to the current SURF block
    text: str

    @property
    def numeric_fields(self) -> tuple[str, ...]:
        """Fields that do not start with ``"``; parse each with :func:`parse_number`."""
        return tuple(f for f in self.fields if not f.startswith('"'))


@dataclass(frozen=True)
class SurfaceBlock:
    """Tokens of one ``SURF n`` block, excluding the ``SURF`` line itself."""

    index: int
    tokens: tuple[Token, ...]
    start_line: int


@dataclass(frozen=True)
class ZmxDocument:
    """Lexer output: file-level tokens before the first SURF (file order, duplicates kept),
    surface blocks, and the merit/tolerance trailer after the last block (TRCX, OPDX, BLNK,
    TOL, MNUM, ...). An empty trailer is valid (F-lexer-11).

    ``legacy_format`` is True when no token after the first SURF is indented (F-lexer-5);
    VERS is not consulted.
    """

    header: tuple[Token, ...]
    surfaces: tuple[SurfaceBlock, ...]
    trailer: tuple[Token, ...]
    legacy_format: bool

    def header_first(self, keyword: str) -> Token | None:
        """First header token with ``keyword`` (VERS, MODE, UNIT, NAME, ENPD, PWAV use this)."""
        kw = keyword.upper()
        return next((t for t in self.header if t.keyword == kw), None)

    def header_all(self, keyword: str) -> tuple[Token, ...]:
        """All header tokens with ``keyword`` in file order (WAVM uses this)."""
        kw = keyword.upper()
        return tuple(t for t in self.header if t.keyword == kw)


# --- Lens model ---------------------------------------------------------------


@dataclass(frozen=True)
class Decenter:
    """Coordinate break shared by SCBD (before), SCAD (after) and COORDBRK PARM 1–6.
    ``order``: 0 = decenter then tilt, 1 = tilt then decenter (Zemax convention)."""

    dx: float
    dy: float
    tx_deg: float
    ty_deg: float
    tz_deg: float
    order: int


@dataclass(frozen=True)
class Aperture:
    """One aperture or obscuration (anti-aliased by ``aperture_mask``).

    ``circ``: annulus ``r_min ≤ r ≤ a`` (CLAP field 1 = inner radius; FLAP ->
    ``Aperture("circ", 0, semi_diameter, semi_diameter, 0, 0, False)``, D20);
    ``rect``: half widths ``a`` (x), ``b`` (y) (SQAP); ``ellip``: semi axes ``a``, ``b`` (ELAP).
    ``dx``/``dy``: aperture decenter (OBDC). ``obscuration``: blocks inside instead of outside
    (OBSC, SQAP field 3 = 1).
    """

    kind: Literal["circ", "rect", "ellip"]
    r_min: float
    a: float
    b: float
    dx: float
    dy: float
    obscuration: bool


@dataclass(frozen=True)
class Surface:
    """One surface. Build synthetic ones with :func:`make_surface`/:func:`paraxial_surface`;
    the loader passes every field explicitly (no silent defaults, F-geom-2).

    - ``parm`` stores every PARM line verbatim as sorted ``(i, value)``, including index 0 and
      indices the kind does not use (F-geom-4; see ``PARM_INDICES_USED``).
    - MIRROR (D4): ``is_mirror=True`` and ``glass_name=None``; the medium after a mirror is the
      medium before it (positive index; the tracer owns the direction sign).
    - Clipping (D20): only ``apertures`` clip light, in the tracer and in the wave code.
      ``semi_diameter``/``semi_diameter_auto`` are for drawing and the F15 oracle only.
    - PARAXIAL (D1): focal length ``f = parm[PARAXIAL_FOCAL_PARM]``; f > 0 converges, ``f = inf``
      is a plain plane. Reduced ABCD ``[[1, 0], [−1/f, 1]]``; OPL ``−r²/(2f)``, so the transmission
      is ``exp(+i·k0·r²/(2f))`` under D18 (phase = −k0·OPL; plan L311's sign is superseded); ray map
      in the surface local frame ``n·t′ = n·t − h/f`` with t = (dx/dz, dy/dz), h = (x, y), then
      renormalise the direction. Air on both sides (enforced by :func:`build_system`).
      The ray OPL ``−r²/(2f)`` is the thin-lens phase, not the perfect-lens one: past the element the
      ray wavefront differs from the converging sphere by ``−h⁴/(8f³)`` (collimated input; −35.7 waves
      at h = 20 mm, f = 100 mm, 0.55 µm), so ray OPD through PARAXIAL is valid only to O(h⁴/f³). No
      consumer reads ray OPL across a PARAXIAL surface (W7 core L1); the wave code uses
      ``ParaxialOperatorFn``.
    """

    index: int
    kind: SurfaceKind
    curv: float  # 1/R, mm⁻¹
    conic: float
    parm: tuple[tuple[int, float], ...]
    xdat: tuple[tuple[int, float], ...]
    thickness: float  # DISZ to the next surface, mm; may be math.inf; negative after a mirror
    glass_name: str | None  # medium after this surface; None = air
    is_mirror: bool  # GLAS MIRROR
    model_glass: tuple[float, float] | None  # (nd, vd) for ___BLANK or accepted GLAS-line fallback
    semi_diameter: float
    semi_diameter_auto: bool  # DIAM second field 0: Zemax-computed ray height (F15 oracle)
    apertures: tuple[Aperture, ...]
    before: Decenter | None  # SCBD
    after: Decenter | None  # SCAD
    is_stop: bool

    def parm_dense(self, n: int) -> tuple[float, ...]:
        """PARM 1..n as a dense tuple, 0.0 where absent; PARM 0 is excluded (F-geom-3)."""
        values = dict(self.parm)
        return tuple(values.get(i, 0.0) for i in range(1, n + 1))


@dataclass(frozen=True)
class LensSystem:
    name: str
    note: str
    surfaces: tuple[Surface, ...]
    stop_index: int
    wavelengths_um: tuple[float, ...]  # active wavelengths only (F14, F-lexer-8); placeholders dropped
    primary_wl_index: int  # 0-based into wavelengths_um (ZMX PWAV is 1-based)
    enpd_mm: float | None
    gcat: tuple[str, ...]
    source_path: Path = field(compare=False)
    encoding: str = field(compare=False)
    vers: str | None


@dataclass(frozen=True)
class LoadResult:
    ok: bool
    system: LensSystem | None
    message: str
    warnings: tuple[str, ...] = ()
    reason: RejectReason | None = None  # set when ok is False


# --- Parser stage types (W1 ZMX lanes) -------------------------------------------


@dataclass(frozen=True)
class ZmxHeader:
    """File-level values from :class:`HeaderParseFn` (``zmx/parser.py``).

    Active wavelength count = FTYP field 4 when FTYP has ≥ 4 fields, else the number of
    WAVM lines (legacy ``FTYP 0 0``) (F-lexer-8). A missing MODE means SEQ; a missing UNIT
    means MM. ``warnings`` includes ``MULTI_CONFIG_WARNING`` when it applies.
    """

    name: str
    note: str
    mode: str  # "SEQ"
    unit: str  # "MM"
    wavelengths_um: tuple[float, ...]
    primary_wl_index: int  # 0-based
    enpd_mm: float | None
    gcat: tuple[str, ...]
    vers: str | None
    object_thickness: float  # DISZ of SURF 0, mm; may be math.inf
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SurfaceGeometry:
    """Kind-specific part of a surface from :class:`SurfaceKindParseFn`."""

    kind: SurfaceKind
    curv: float
    conic: float
    parm: tuple[tuple[int, float], ...]
    xdat: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class CommonSurfaceFields:
    """Kind-independent part of a surface from :class:`CommonSurfaceParseFn`: DISZ, GLAS,
    DIAM, aperture keywords, STOP, stored-solve and ignored keywords, unknown-keyword rule.
    ``zmx/load.py`` (W2) combines it with :class:`SurfaceGeometry` and the decenters into a
    :class:`Surface` built with every field explicit (F-geom-2)."""

    thickness: float
    glass_name: str | None
    is_mirror: bool
    model_glass: tuple[float, float] | None
    semi_diameter: float
    semi_diameter_auto: bool
    apertures: tuple[Aperture, ...]
    is_stop: bool
    warnings: tuple[str, ...]


class HeaderParseFn(Protocol):
    """``zmx/parser.parse_header``. Raises ``UnsupportedZmx`` (MODE_NSC, UNSUPPORTED_UNIT,
    MALFORMED, NO_SURFACES)."""

    def __call__(self, doc: ZmxDocument) -> ZmxHeader: ...


class SurfaceKindParseFn(Protocol):
    """``zmx/surfaces/{standard,evenasph,oddasphe,toroidal,coordbrk_scbd}.parse_kind``: TYPE, CURV,
    CONI, PARM, XDAT only. Raises ``UnsupportedZmx`` (TOROIDAL_PARAM, MALFORMED)."""

    def __call__(self, block: SurfaceBlock) -> SurfaceGeometry: ...


class CommonSurfaceParseFn(Protocol):
    """``zmx/surfaces/standard.parse_common``: every kind-independent keyword of any kind's block
    (W1 registry C3). Raises ``UnsupportedZmx`` (UNSUPPORTED_KEYWORD, MALFORMED)."""

    def __call__(self, block: SurfaceBlock) -> CommonSurfaceFields: ...


class DecenterParseFn(Protocol):
    """``zmx/surfaces/coordbrk_scbd.parse_decenters``: (SCBD before, SCAD after). Raises
    ``UnsupportedZmx`` (SCBD_FLAGS, MALFORMED)."""

    def __call__(self, block: SurfaceBlock) -> tuple[Decenter | None, Decenter | None]: ...


class CoordbrkDecenterFn(Protocol):
    """``zmx/surfaces/coordbrk_scbd.coordbrk_decenter``: COORDBRK PARM 1–6 -> :class:`Decenter`."""

    def __call__(self, geometry: SurfaceGeometry) -> Decenter: ...


class LoadZmxFn(Protocol):
    """Signature of ``optray.zmx.load.load_zmx`` (D2). Never raises; all failures become
    ``LoadResult(ok=False, reason=..., message=REJECT_MESSAGES[...].format(...))``.
    v1.4: optional keyword ``glass`` injects a GlassProvider (default: a process-wide cached
    ``default_glass_provider()``)."""

    def __call__(self, path: Path, *, glass: Any = None) -> LoadResult: ...


# --- Synthetic systems (D1) ---------------------------------------------------------

_SURFACE_DEFAULTS: MappingProxyType[str, object] = MappingProxyType(
    {
        "curv": 0.0,
        "conic": 0.0,
        "parm": (),
        "xdat": (),
        "thickness": 0.0,
        "glass_name": None,
        "is_mirror": False,
        "model_glass": None,
        "semi_diameter": 0.0,
        "semi_diameter_auto": True,
        "apertures": (),
        "before": None,
        "after": None,
        "is_stop": False,
    }
)


def make_surface(index: int, kind: SurfaceKind = "STANDARD", **overrides: object) -> Surface:
    """Surface with D1 defaults (flat, air, no apertures, auto semi-diameter 0); ``overrides``
    replace any field. Unknown names raise ``TypeError``."""
    return Surface(index=index, kind=kind, **{**_SURFACE_DEFAULTS, **overrides})  # type: ignore[arg-type]


def paraxial_surface(
    index: int,
    f_mm: float,
    thickness_mm: float,
    *,
    aperture_radius_mm: float | None = None,
    is_stop: bool = False,
) -> Surface:
    """Ideal thin lens (``kind="PARAXIAL"``). A radius adds ``Aperture("circ", 0, r, r, 0, 0, False)``
    and is also used as the drawn semi-diameter."""
    if aperture_radius_mm is None:
        extra: dict[str, object] = {}
    else:
        r = aperture_radius_mm
        extra = {
            "apertures": (Aperture("circ", 0.0, r, r, 0.0, 0.0, False),),
            "semi_diameter": r,
            "semi_diameter_auto": False,
        }
    return make_surface(
        index,
        "PARAXIAL",
        parm=((PARAXIAL_FOCAL_PARM, f_mm),),
        thickness=thickness_mm,
        is_stop=is_stop,
        **extra,
    )


def build_system(
    surfaces: Sequence[Surface],
    *,
    name: str = "synthetic",
    note: str = "",
    wavelengths_um: tuple[float, ...] = (0.5875618,),
    primary_wl_index: int = 0,
    stop_index: int | None = None,
    enpd_mm: float | None = None,
    gcat: tuple[str, ...] = (),
    vers: str | None = None,
    source_path: Path = Path("<synthetic>"),
    encoding: str = "synthetic",
) -> LensSystem:
    """Build a synthetic ``LensSystem`` (tests; the only way to get ``PARAXIAL``) (D1).

    Raises ``ValueError`` unless: indices are exactly ``0..len−1`` in order (no renumbering,
    no object surface prepended); at most one surface has ``is_stop``; ``stop_index`` equals
    that surface's index, or 1 when no surface is marked (None picks it); ``primary_wl_index``
    is valid; every PARAXIAL surface has air on both sides and is not a mirror.
    """
    surfaces = tuple(surfaces)
    indices = [s.index for s in surfaces]
    if indices != list(range(len(surfaces))):
        raise ValueError(f"surface indices must be 0..{len(surfaces) - 1} in order, got {indices}")
    stops = [s.index for s in surfaces if s.is_stop]
    if len(stops) > 1:
        raise ValueError(f"more than one stop surface: {stops}")
    expected_stop = stops[0] if stops else 1
    if stop_index is not None and stop_index != expected_stop:
        raise ValueError(f"stop_index {stop_index} != {expected_stop}")
    if not 0 <= expected_stop < len(surfaces):
        raise ValueError(f"stop index {expected_stop} outside 0..{len(surfaces) - 1}")
    if not 0 <= primary_wl_index < len(wavelengths_um):
        raise ValueError(f"primary_wl_index {primary_wl_index} outside wavelengths_um")
    for s in surfaces:
        if s.kind != "PARAXIAL":
            continue
        before = surfaces[s.index - 1] if s.index > 0 else None
        if s.index == 0 or s.glass_name is not None or s.model_glass is not None or s.is_mirror:
            raise ValueError(f"PARAXIAL surface {s.index} needs air on both sides")
        if before is not None and (before.glass_name is not None or before.model_glass is not None):
            raise ValueError(f"PARAXIAL surface {s.index} needs air on both sides")
    return LensSystem(
        name=name,
        note=note,
        surfaces=surfaces,
        stop_index=expected_stop,
        wavelengths_um=tuple(wavelengths_um),
        primary_wl_index=primary_wl_index,
        enpd_mm=enpd_mm,
        gcat=tuple(gcat),
        source_path=source_path,
        encoding=encoding,
        vers=vers,
    )
