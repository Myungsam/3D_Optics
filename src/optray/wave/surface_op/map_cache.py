"""Build-time map cache shared by the surface operators (a1 thin, a2 inverse-aim; W6 row 4a, replay).

An operator's map (rays, OPL, masks, output plane and pilot) depends on everything of a call but the
envelope ``u``: :func:`plane_key`. :class:`MapCache` keeps the maps of the last few keys, thread-safe
(sessions replay from worker threads). It lives here so that a1 does not depend on a2 (I3 R2 N2).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Hashable

import numpy as np

from optray.contracts.wave_types import Field, PilotState

__all__ = ["MapCache", "plane_key"]


def plane_key(field: Field, pilot: PilotState) -> Hashable:
    """Everything of a surface-operator call but the envelope ``u``: grid, plane, medium, reference, pilot."""
    ref_q = None if field.ref_Q is None else np.asarray(field.ref_Q).tobytes()
    return (
        field.u.shape,
        field.dx,
        field.dy,
        field.wl0_um,
        field.n,
        field.s_mm,
        field.representation,
        ref_q,
        field.ref_R,
        field.frame.matrix,
        np.asarray(pilot.Q).tobytes(),
        pilot.s_mm,
        pilot.n,
        pilot.wl0_um,
        pilot.frame.matrix,
    )


class MapCache:
    """Thread-safe LRU of at most ``size`` values (least recently used dropped); ``nbytes`` sums the values'
    own ``nbytes`` (maps), 0 for values without one."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._lock = threading.Lock()
        self._maps: OrderedDict[Hashable, object] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._maps)

    def get(self, key: Hashable) -> object | None:
        with self._lock:
            value = self._maps.get(key)
            if value is not None:
                self._maps.move_to_end(key)
            return value

    def put(self, key: Hashable, value: object) -> None:
        with self._lock:
            self._maps[key] = value
            self._maps.move_to_end(key)
            while len(self._maps) > self._size:
                self._maps.popitem(last=False)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return sum(getattr(v, "nbytes", 0) for v in self._maps.values())
