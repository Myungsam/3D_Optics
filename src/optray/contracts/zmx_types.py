"""ZMX lens model, lexer tokens and rejection codes (contract v0).

Implements plan §3.1 (``optray/contracts/zmx_types.py`` block), §3.2 (surface
keyword whitelist, block boundaries), F2/F4/F6/F12/F13/F14 and the AC-2
rejection messages. Plan §3 RC-2: this module is the only definition site of
these types; implementations (``optray.zmx.*``) import from here.

Conventions
-----------
- All lengths are mm, wavelengths are µm. ``CURV`` is 1/R in mm⁻¹.
- ``Surface.index`` is the ZMX ``SURF n`` number; surface 0 is the object
  surface. ``thickness`` may be ``math.inf`` (``DISZ INFINITY``).
- Every field is hashable (tuples, never dicts), so ``LensSystem`` supports
  ``==`` and ``hash()`` (AC-3, AC-22). ``source_path`` and ``encoding`` are
  excluded from comparison and hashing (AC-3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol

# --- Surface kinds -----------------------------------------------------------

SurfaceKind = Literal["STANDARD", "EVENASPH", "ODDASPHE", "COORDBRK", "TOROIDAL", "PARAXIAL"]
"""Surface ``TYPE``. ``PARAXIAL`` is internal only: the loader never produces it;
only :func:`build_system` does (plan §3, AC-8/9/13/14/15). A ``SURF`` without a
``TYPE`` line is ``STANDARD``. ``GLAS MIRROR`` is not a kind: it sets
``Surface.is_mirror`` on any kind."""

ZMX_SURFACE_KINDS: tuple[str, ...] = ("STANDARD", "EVENASPH", "ODDASPHE", "COORDBRK", "TOROIDAL")
"""Kinds the loader accepts from a file. Anything else -> ``RejectReason.UNSUPPORTED_TYPE``."""

INTERNAL_SURFACE_KINDS: tuple[str, ...] = ("PARAXIAL",)

PARAXIAL_FOCAL_PARM = 1
"""For ``kind == "PARAXIAL"``, ``parm`` entry ``(PARAXIAL_FOCAL_PARM, f_mm)`` holds the focal length
(phase ``−k r²/2f``, ray deflection ``u′ = u − h/f``, ABCD ``[[1,0],[−1/f,1]]``)."""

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

LEGACY_BLOCK_TERMINATORS: frozenset[str] = frozenset({"BLNK", "TOL", "TOLE", "MNUM", "MOFF", "CONF"})
"""Old-format files (F4, no indentation) end a surface block at these keywords.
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


# --- Rejection -----------------------------------------------------------------


class RejectReason(StrEnum):
    """Machine-readable reason for a load rejection (AC-1 batch columns, AC-2)."""

    ZOS_BINARY = "zos_binary"
    UNKNOWN_BINARY = "unknown_binary"
    ZIP_NO_ZMX = "zip_no_zmx"
    ZIP_INNER = "zip_inner"
    MODE_NSC = "mode_nsc"
    UNSUPPORTED_TYPE = "unsupported_type"
    UNSUPPORTED_KEYWORD = "unsupported_keyword"
    SCBD_FLAGS = "scbd_flags"
    TOROIDAL_ZERNIKE = "toroidal_zernike"
    NO_SURFACES = "no_surfaces"
    GLASS_UNRESOLVED = "glass_unresolved"


REJECT_MESSAGES: MappingProxyType[RejectReason, str] = MappingProxyType(
    {
        RejectReason.ZOS_BINARY: "미지원: 바이너리 ZOS 계열 컨테이너 (텍스트 ZMX 아님)",
        RejectReason.UNKNOWN_BINARY: "미지원: 이진/알 수 없는 ZMX 형식 (헤더 {header_hex})",
        RejectReason.ZIP_NO_ZMX: "미지원: ZIP 컨테이너 (렌즈 ZMX 없음)",
        RejectReason.ZIP_INNER: "미지원: ZIP 내부 ZMX — {detail}",
        RejectReason.MODE_NSC: "미지원: MODE NSC",
        RejectReason.UNSUPPORTED_TYPE: "미지원: TYPE {type_name} (SURF {surf})",
        RejectReason.UNSUPPORTED_KEYWORD: "미지원: 키워드 {keyword} (SURF {surf})",
        RejectReason.SCBD_FLAGS: "미지원: SCBD 플래그 (SURF {surf})",
        RejectReason.TOROIDAL_ZERNIKE: "미지원: TOROIDAL Zernike 항 (SURF {surf})",
        RejectReason.NO_SURFACES: "미지원: SURF 없음",
        RejectReason.GLASS_UNRESOLVED: "유리 미해결: {name} (SURF {surf})",
    }
)
"""``str.format`` templates; the exact AC-2 regexes match these. ``ZIP_INNER`` ``detail``
is the inner file's message without the ``미지원: `` prefix (e.g. ``MODE NSC``)."""


class UnsupportedZmx(Exception):
    """Raised inside the loader pipeline; :class:`LoadZmxFn` converts it to a failed
    :class:`LoadResult` (``load_zmx`` never raises)."""

    def __init__(self, reason: RejectReason, message: str, surface_index: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.surface_index = surface_index


# --- Decoding and lexing ------------------------------------------------------


@dataclass(frozen=True)
class DecodedText:
    """Output of ``zmx/decode.py`` (order: EC03 -> ZIP -> BOM)."""

    text: str
    encoding: str  # e.g. "utf-16-le-bom", "utf-8-bom", "utf-8", "ascii"
    container: Literal["plain", "zip"] = "plain"
    inner_name: str | None = None  # member name when container == "zip"


@dataclass(frozen=True)
class Token:
    """One ZMX line: upper-cased keyword plus raw whitespace-split fields (F4: case-insensitive)."""

    keyword: str
    fields: tuple[str, ...]
    line_no: int  # 1-based line in the decoded text
    indented: bool  # new format: indented lines belong to the current SURF block


@dataclass(frozen=True)
class SurfaceBlock:
    """Tokens of one ``SURF n`` block, excluding the ``SURF`` line itself."""

    index: int
    tokens: tuple[Token, ...]
    start_line: int


@dataclass(frozen=True)
class ZmxDocument:
    """Lexer output: file-level tokens before the first SURF, surface blocks, and the
    merit/tolerance trailer after the last block (TRCX, OPDX, BLNK, TOL, ...)."""

    header: tuple[Token, ...]
    surfaces: tuple[SurfaceBlock, ...]
    trailer: tuple[Token, ...]
    legacy_format: bool  # F4 old format (no indentation, no VERS)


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

    ``circ``: annulus ``r_min ≤ r ≤ a`` (CLAP field 1 = inner radius, FLAP);
    ``rect``: half widths ``a`` (x), ``b`` (y) (SQAP); ``ellip``: semi axes ``a``, ``b`` (ELAP).
    ``dx``/``dy``: aperture decenter (OBDC). ``obscuration``: blocks inside instead of outside (OBSC, SQAP field 3 = 1).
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
    index: int
    kind: SurfaceKind
    curv: float  # 1/R, mm⁻¹
    conic: float
    parm: tuple[tuple[int, float], ...]  # sorted (i, value); EVENASPH PARM 1–8 = r²…r¹⁶, ODDASPHE r¹…r⁸
    xdat: tuple[tuple[int, float], ...]
    thickness: float  # DISZ to the next surface, mm; may be math.inf; negative after a mirror
    glass_name: str | None  # None = same medium as air/vacuum
    is_mirror: bool  # GLAS MIRROR
    model_glass: tuple[float, float] | None  # (nd, vd) for ___BLANK or accepted GLAS-line fallback
    semi_diameter: float
    semi_diameter_auto: bool  # DIAM second field 0: Zemax-computed ray height (F15 oracle)
    apertures: tuple[Aperture, ...]
    before: Decenter | None  # SCBD
    after: Decenter | None  # SCAD
    is_stop: bool


@dataclass(frozen=True)
class LensSystem:
    name: str
    note: str
    surfaces: tuple[Surface, ...]
    stop_index: int
    wavelengths_um: tuple[float, ...]  # active wavelengths only (FTYP field 4, F14); placeholders dropped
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


# --- Free-function signatures (implemented in optray.zmx.load) ---------------


class LoadZmxFn(Protocol):
    """Signature of ``optray.zmx.load.load_zmx``. Never raises; all failures become
    ``LoadResult(ok=False, reason=..., message=REJECT_MESSAGES[...])``."""

    def __call__(self, path: Path) -> LoadResult: ...


def build_system(surfaces: Sequence[Surface], **meta: object) -> LensSystem:
    """Build a synthetic ``LensSystem`` for tests (the only way to get ``PARAXIAL``).

    ``meta`` supplies the remaining ``LensSystem`` fields; defaults are for v1.
    """
    raise NotImplementedError("contract v0 stub")
