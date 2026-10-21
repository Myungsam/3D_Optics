"""Nominal focal lengths: ZMX NAME/NOTE text, NAME-mismatch warning, nominal_values.csv lookup.

Works on plain strings; it does not depend on the ZMX header parser.
"""
from __future__ import annotations

import csv
import re
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path

from optray import config

_NUM = r"(\d+(?:\.\d+)?)"
# "f = 150.0000 mm", "EFL = 6 mm", "EFL: 6mm"
_NAME_F_RE = re.compile(r"(?<![A-Za-z])(?:f|EFL)\s*[=:]\s*" + _NUM + r"\s*mm", re.IGNORECASE)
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
    """Focal length (mm) stated as ``f = ... mm`` or ``EFL = ... mm`` in NAME, else None."""
    m = _NAME_F_RE.search(name)
    return float(m.group(1)) if m else None


def parse_note_lens(note: str) -> NoteLens | None:
    """Parse an Edmund-style ``LENS <type> <dia> X <efl>`` NOTE (any line of a joined NOTE)."""
    m = _NOTE_LENS_RE.search(note)
    if not m:
        return None
    return NoteLens(m.group(1).upper(), float(m.group(2)), float(m.group(3)))


def name_mismatch_warn_rel(constants_path: Path | None = None) -> float:
    path = constants_path or config.repo_root() / "tests" / "data" / "ac_constants.toml"
    with open(path, "rb") as f:
        return float(tomllib.load(f)["ac06"]["name_mismatch_warn_rel"])


def check_name_mismatch(
    name: str, computed_efl_mm: float, tol_rel: float | None = None
) -> str | None:
    """Warn (NameMismatchWarning) and return the message when NAME's f differs from the EFL
    by more than ``tol_rel`` (default: ac06.name_mismatch_warn_rel). None if consistent or absent."""
    stated = parse_name_focal_length(name)
    if stated is None:
        return None
    tol = name_mismatch_warn_rel() if tol_rel is None else tol_rel
    rel = abs(stated - computed_efl_mm) / abs(computed_efl_mm)
    if rel <= tol:
        return None
    msg = (f"NAME states f = {stated:g} mm but the computed EFL is {computed_efl_mm:g} mm "
           f"({rel:.1%} difference); the NAME value is not trusted")
    warnings.warn(msg, NameMismatchWarning, stacklevel=2)
    return msg


def lookup_nominal(
    part: str, quantity: str = "efl", csv_path: Path | None = None
) -> NominalValue | None:
    """First ``kind == nominal`` row of ``part``/``quantity`` in nominal_values.csv, else None."""
    path = csv_path or config.repo_root() / "tests" / "data" / "nominal_values.csv"
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["part"] == part and r["quantity"] == quantity and r["kind"] == "nominal":
                tol = r["tol_rel_mfr"]
                return NominalValue(part, quantity, float(r["value_mm"]),
                                    float(r["ref_lambda_um"]), r["kind"],
                                    float(tol) if tol else None)
    return None
