"""Finite-number helpers shared by the surface kind parsers.

Both raise ``ValueError`` (like :func:`parse_number`), which each kind parser maps to MALFORMED.
"""

from __future__ import annotations

import math

from optray.contracts.zmx_types import parse_number


def finite_number(text: str) -> float:
    """:func:`parse_number`, but ``INFINITY`` and overflowing literals such as ``1e999`` are errors."""
    value = parse_number(text)
    if not math.isfinite(value):
        raise ValueError(f"not a finite ZMX number: {text!r}")
    return value


def index_number(text: str) -> int:
    """A ``PARM``/``XDAT`` index: a finite, non-negative whole number (``2`` or ``2.0``)."""
    value = finite_number(text)
    if value != int(value) or value < 0:
        raise ValueError(f"not a PARM/XDAT index: {text!r}")
    return int(value)
