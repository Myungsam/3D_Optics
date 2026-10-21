"""Progressive intensity accumulator for Abbe mask imaging and LED sums (plan §2(c), AC-19).

Implements :class:`~optray.contracts.source_imaging_types.ProgressiveAccumulator`: a running
weighted sum of non-negative intensity maps. ``image()`` is the weighted mean, so the estimate is
usable (and correctly scaled) after any number of ``add`` calls, which is what lets the GUI show a
256² preview after the first Abbe point and refine it batch by batch.

Not thread-safe: one worker owns an accumulator; hand ``image()`` copies to other threads.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import Generation, ProgressKind, ProgressUpdate


class IntensityAccumulator:
    """Weighted running mean of intensity maps with monotonic progress in [0, 1].

    ``is_preview`` is fixed at construction: a preview-grid accumulator stays a preview even when
    all its points are in; the imager then starts a full-grid accumulator with ``is_preview=False``.
    """

    def __init__(
        self,
        n_total: int,
        dx_mm: float = 0.0,
        dy_mm: float = 0.0,
        *,
        is_preview: bool = False,
    ) -> None:
        if n_total < 1:
            raise ValueError(f"n_total must be >= 1, got {n_total}")
        self.n_done = 0
        self.n_total = int(n_total)
        self.is_preview = is_preview
        self.dx_mm = dx_mm
        self.dy_mm = dy_mm
        self._sum: NDArray[np.float64] | None = None
        self._weight = 0.0

    def add(self, intensity: NDArray[np.float64], weight: float = 1.0) -> None:
        if not (math.isfinite(weight) and weight >= 0.0):
            raise ValueError(f"weight must be finite and >= 0, got {weight}")
        arr = np.asarray(intensity, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"intensity must be 2-D, got shape {arr.shape}")
        if self._sum is None:
            self._sum = np.zeros_like(arr)
        elif arr.shape != self._sum.shape:
            raise ValueError(f"intensity shape {arr.shape} != accumulated shape {self._sum.shape}")
        self._sum += weight * arr
        self._weight += weight
        self.n_done += 1

    def image(self) -> NDArray[np.float64]:
        """Weighted mean of everything added so far (a copy); zeros while the total weight is 0."""
        if self._sum is None:
            raise ValueError("no intensity has been added yet")
        if self._weight == 0.0:
            return np.zeros_like(self._sum)
        return self._sum / self._weight

    @property
    def progress(self) -> float:
        return min(self.n_done / self.n_total, 1.0)

    def to_update(
        self,
        kind: ProgressKind,
        generation: Generation,
        *,
        done: bool = False,
        cancelled: bool = False,
        with_image: bool = True,
        message: str = "",
    ) -> ProgressUpdate:
        """Snapshot as a :class:`ProgressUpdate`; ``with_image=False`` gives a heartbeat-only one."""
        has_image = with_image and self._sum is not None
        return ProgressUpdate(
            kind=kind,
            generation=generation,
            progress=self.progress,
            n_done=self.n_done,
            n_total=self.n_total,
            image=self.image() if has_image else None,
            dx_mm=self.dx_mm,
            dy_mm=self.dy_mm,
            is_preview=self.is_preview,
            done=done,
            cancelled=cancelled,
            message=message,
        )
