"""Nominal focal lengths: ZMX NAME/NOTE text, NAME-mismatch warning, nominal_values.csv lookup.

Works on plain strings; it does not depend on the ZMX header parser.
"""

from __future__ import annotations

import csv
import math
import re
import tomllib
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from optray import config
from optray.contracts.zmx_types import NAME_MISMATCH_WARN_REL, NAME_MISMATCH_WARNING

_NUM = r"(\d+(?:\.\d+)?)"
# "f = 150.0000 mm", "f = -50.0 mm" (diverging), "EFL = 6 mm", "EFL: 6mm"
_NAME_F_RE = re.compile(r"(?<![A-Za-z])(?:f|EFL)\s*[=:]\s*([+\-−]?)" + _NUM + r"\s*mm", re.IGNORECASE)
# Edmund NOTE: "LENS ACH 3 X 6 MGF2 TS" -> type ACH, diameter 3, EFL 6
_NOTE_LENS_RE = re.compile(r"\bLENS\s+([A-Z0-9]+)\s+" + _NUM + r"\s*X\s*" + _NUM, re.IGNORECASE)


class NameMismatchWarning(UserWarning):
    """The focal length stated in the ZMX NAME disagrees with the computed EFL."""


@dataclass(frozen=True)
class NoteLens:
    kind: str
    diameter_mm: float
    efl_mm: float


@dataclass(frozen=True)
class NominalValue:
    part: str
    quantity: str
    value_mm: float
    ref_lambda_um: float
    kind: str
    tol_rel_mfr: float | None


def parse_name_focal_length(name: str) -> float | None:
    """Signed focal length (mm) stated as ``f = ... mm`` or ``EFL = ... mm`` in NAME, else None."""
    m = _NAME_F_RE.search(name)
    if not m:
        return None
    value = float(m.group(2))
    return -value if m.group(1) in ("-", "−") else value


def parse_note_lens(note: str) -> NoteLens | None:
    """Parse an Edmund-style ``LENS <type> <dia> X <efl>`` NOTE (any line of a joined NOTE)."""
    m = _NOTE_LENS_RE.search(note)
    if not m:
        return None
    return NoteLens(m.group(1).upper(), float(m.group(2)), float(m.group(3)))


def name_mismatch_warn_rel(constants_path: Path | None = None) -> float:
    """``ac06.name_mismatch_warn_rel`` from ac_constants.toml. Test/report tooling only: runtime
    code uses the contract constant ``NAME_MISMATCH_WARN_REL``, never tests/data."""
    path = constants_path or config.repo_root() / "tests" / "data" / "ac_constants.toml"
    with open(path, "rb") as f:
        return float(tomllib.load(f)["ac06"]["name_mismatch_warn_rel"])


def name_mismatch_message(name: str, computed_efl_mm: float, tol_rel: float = NAME_MISMATCH_WARN_REL) -> str | None:
    """The ``NAME_MISMATCH_WARNING`` message when NAME's |f| differs from |EFL| by more than
    ``tol_rel``, without a Python warning (``load_zmx`` reports through ``LoadResult.warnings``).
    Magnitudes are compared (a sign-less NAME of a diverging lens is fine). None if consistent,
    absent, or the EFL is zero / non-finite."""
    stated = parse_name_focal_length(name)
    if stated is None or not math.isfinite(computed_efl_mm) or computed_efl_mm == 0.0:
        return None
    rel = abs(abs(stated) - abs(computed_efl_mm)) / abs(computed_efl_mm)
    if rel <= tol_rel:
        return None
    return NAME_MISMATCH_WARNING.format(stated=stated, efl=computed_efl_mm, rel=rel)


def check_name_mismatch(name: str, computed_efl_mm: float, tol_rel: float = NAME_MISMATCH_WARN_REL) -> str | None:
    """:func:`name_mismatch_message` that also warns (NameMismatchWarning) when it returns a message."""
    msg = name_mismatch_message(name, computed_efl_mm, tol_rel)
    if msg is not None:
        warnings.warn(msg, NameMismatchWarning, stacklevel=2)
    return msg


@lru_cache(maxsize=8)
def _nominal_rows(path: Path) -> dict[tuple[str, str], NominalValue]:
    rows: dict[tuple[str, str], NominalValue] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["part"], r["quantity"])
            if r["kind"] == "nominal" and key not in rows:
                tol = r["tol_rel_mfr"]
                rows[key] = NominalValue(
                    r["part"],
                    r["quantity"],
                    float(r["value_mm"]),
                    float(r["ref_lambda_um"]),
                    r["kind"],
                    float(tol) if tol else None,
                )
    return rows


def lookup_nominal(part: str, quantity: str = "efl", csv_path: Path | None = None) -> NominalValue | None:
    """First ``kind == nominal`` row of ``part``/``quantity`` in nominal_values.csv, else None.

    Test/report tooling: the default file lives under tests/data and is not shipped, so runtime
    code must not call this. The parsed file is cached per path.
    """
    path = csv_path or config.repo_root() / "tests" / "data" / "nominal_values.csv"
    return _nominal_rows(Path(path)).get((part, quantity))
