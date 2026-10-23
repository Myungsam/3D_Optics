"""Real section backend (W5 lane section-real): ``SectionResult`` from a ``FieldCache``.

``build_section`` is the pure, stateless form of ``engine/session.section_at`` (so the session
can cache per generation around it): clamp ``s`` to the session and cache ranges
(``s_clamped``), deduplicate the warnings, and put wave, ideal and medium on the cache's grid
with ISO 11146 radii (NaN when the plane is dark). Any ``FieldCache`` works; a ``GsmPipeline``
cache (C6) returns a real sqrt(I) plane field, so ``|u|^2`` is its intensity. A per-query ``cancel``
token goes to ``at`` / ``warnings_at`` (v1.12, CCR perf-session 1) of a cache whose methods take the
keyword; a pre-v1.12 cache is called without it.

``ideal_at`` then ``medium_mask`` run as one task on ``SECTION_HELPER_THREADS`` (1) helper thread, under
``wave.fft.fft_threads_scope(1)``, while the caller runs ``warnings_at`` / ``at``, so a section costs about
its field query (a GSM cache's mode sum) instead of the sum of the four calls (W6 drain, GSM section p95).
The calls and their arguments are unchanged, so the result is bit-identical; a helper's exception reaches
the caller. R8: ``Session.section_at`` runs the caller under ``fft_threads_scope(SECTION_FFT_THREADS)`` = the
interactive budget minus the helper (4 - 1), so a query's own split work (a GSM mode pool of 3) plus its
helper use at most 4 threads (one helper rather than two: a mode pool of 2 cost the GSM p95 ~25 %). A query
whose ``warnings_at`` / ``at`` raises (a cancelled section) cancels its helper if it has not started and
ignores it if it runs. The persistent pool has room for two queries' helpers, so the next query never waits
for such a leftover (I6 R2 L3); while it finishes (one ``ideal_at`` + ``medium_mask``, tens of ms) the lane
may briefly run 1 thread over its budget. No thread outlives the pool.

``led_section_result`` wraps one progressive LED image (``ProgressUpdate.image``) as a
``SectionResult``. An LED image has no ideal reference and no medium information, so ``ideal``
is all zeros (radius NaN) and ``medium_mask`` all False.
"""

from __future__ import annotations

import inspect
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import S_CLAMPED_WARNING, ProgressUpdate, SectionResult, SectionTier
from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import CancelToken, FieldCache, WaveWarning
from optray.wave.fft import fft_threads_scope
from optray.wave.metrics import iso11146_moments

__all__ = ["SECTION_HELPER_THREADS", "build_section", "led_section_result"]

SECTION_HELPER_THREADS = 1
"""Threads per query that run ``ideal_at`` and ``medium_mask`` beside the caller's field query."""

_helpers = ThreadPoolExecutor(2 * SECTION_HELPER_THREADS, thread_name_prefix="optray-section")
# room for a failed query's leftover helper beside the next query's (module docstring, I6 R2 L3)


def _helper(cache: FieldCache, s: float) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    with fft_threads_scope(1):
        ideal = np.asarray(cache.ideal_at(s), dtype=np.float64)
        return ideal, np.asarray(cache.medium_mask(s), dtype=np.bool_)


def _radius(intensity: NDArray[np.float64], dx: float, dy: float) -> tuple[float, float]:
    try:
        m = iso11146_moments(intensity, dx, dy)
    except ValueError:  # no signal above the noise floor
        return (math.nan, math.nan)
    return (m.wx, m.wy)


@lru_cache(maxsize=64)
def _takes_cancel(cls: type) -> bool:
    """True when ``cls.at`` and ``cls.warnings_at`` both accept the v1.12 ``cancel`` keyword."""

    def takes(name: str) -> bool:
        try:
            params = inspect.signature(getattr(cls, name)).parameters.values()
        except (AttributeError, TypeError, ValueError):
            return False
        return any(p.name == "cancel" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)

    return takes("at") and takes("warnings_at")


def build_section(
    cache: FieldCache,
    s_req: float,
    s_range: tuple[float, float],
    generation: int,
    tier: SectionTier = "auto",
    *,
    cancel: CancelToken | None = None,
) -> SectionResult:
    """Section of ``cache`` at ``s_req`` clamped to ``s_range`` and ``cache.s_range()``.

    ``tier`` is informational: the caller has already picked the cache, and ``is_preview`` is
    the cache's own flag. ``cancel`` is forwarded to ``at`` / ``warnings_at`` (module docstring).
    Raises ``ValueError`` for a NaN ``s_req``.
    """
    s_req = float(s_req)
    if math.isnan(s_req):
        raise ValueError("s_mm is NaN")
    lo, hi = s_range
    c_lo, c_hi = cache.s_range()
    s = min(max(s_req, lo, c_lo), hi, c_hi)
    clamped: tuple[WaveWarning, ...] = (("s_clamped", S_CLAMPED_WARNING),) if s != s_req else ()
    kw = {"cancel": cancel} if cancel is not None and _takes_cancel(type(cache)) else {}
    helper = _helpers.submit(_helper, cache, s)
    try:
        warnings = tuple(dict.fromkeys((*clamped, *cache.warnings_at(s, **kw))))
        field = cache.at(s, **kw)
    except BaseException:  # a cancelled (or failed) query drops its helper: one not started never runs
        helper.cancel()
        raise
    amp = np.abs(field.u).astype(np.float64)
    wave = amp * amp
    radius_wave = _radius(wave, field.dx, field.dy)
    ideal, medium = helper.result()
    return SectionResult(
        s_mm=s, generation=generation, wave=wave, ideal=ideal, medium_mask=medium, dx_mm=field.dx, dy_mm=field.dy,
        frame=field.frame, radius_wave_mm=radius_wave,
        radius_ideal_mm=_radius(ideal, field.dx, field.dy), is_preview=cache.is_preview, warnings=warnings,
    )  # fmt: skip


def led_section_result(update: ProgressUpdate, s: float, frame: Frame) -> SectionResult:
    """``SectionResult`` of an LED progressive ``update`` at plane ``s`` (frame ``frame``).

    ``ideal`` is zeros (no LED reference) and ``medium_mask`` all False. ``is_preview`` and the
    generation come from the update. ``ValueError`` when the update carries no image.
    """
    if update.image is None:
        raise ValueError("progress update has no image")
    wave = np.asarray(update.image, dtype=np.float64)
    return SectionResult(
        s_mm=float(s), generation=update.generation, wave=wave, ideal=np.zeros_like(wave),
        medium_mask=np.zeros(wave.shape, dtype=np.bool_), dx_mm=update.dx_mm, dy_mm=update.dy_mm,
        frame=frame, radius_wave_mm=_radius(wave, update.dx_mm, update.dy_mm),
        radius_ideal_mm=(math.nan, math.nan), is_preview=update.is_preview, warnings=(),
    )  # fmt: skip
