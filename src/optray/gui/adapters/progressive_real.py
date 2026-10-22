"""Real progressive backend (plan §2(c), AC-19): scheduler job fn that drains an accumulator iterator.

``progressive_job(make_iter)`` returns a ``fn(ctx)`` for ``Scheduler.submit``. ``make_iter(token)``
builds the accumulator iterator (LED ``led_section_iter``, mask ``image_mask``) and is handed the
job's cancel token, so the producer can also stop inside a batch.

- Preview first: the iterator's own order is kept; the job never reorders or skips tiers.
- Progress is monotonic across tiers: a preview accumulator reports into ``[0, PREVIEW_SHARE]`` and a
  full one into ``[PREVIEW_SHARE, 1]``; a later tier can never lower an earlier value.
- One terminal update: the scheduler sends it. Returning normally gives ``done`` (progress 1, the
  last image), cancelling gives ``done`` + ``cancelled``, and an exception from the iterator
  propagates so the scheduler sends the ``failed`` update. The job never sends a terminal itself.
- Warnings: an accumulator's optional ``warnings`` attribute is forwarded (de-duplicated) to ``ctx.report``;
  the scheduler carries them onto every later update, the terminal one included.
- ``ctx.checkpoint()`` runs before every batch is pulled, so cancel is seen within one batch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from optray.contracts.engine_api import ProgressUpdate
from optray.contracts.source_imaging_types import ProgressiveAccumulator
from optray.contracts.wave_types import CancelToken
from optray.engine.scheduler import JobContext

PREVIEW_SHARE = 0.1
"""Fraction of the progress bar spent on preview tiers."""

__all__ = ["PREVIEW_SHARE", "progressive_job"]


def _snapshot(acc: ProgressiveAccumulator, ctx: JobContext) -> ProgressUpdate:
    """Accumulator state as an update (``IntensityAccumulator.to_update`` when it has one)."""
    to_update = getattr(acc, "to_update", None)
    if to_update is not None:
        return to_update(ctx.kind, ctx.generation)
    has_image = acc.n_done > 0
    return ProgressUpdate(
        kind=ctx.kind,
        generation=ctx.generation,
        progress=acc.progress,
        n_done=acc.n_done,
        n_total=acc.n_total,
        image=acc.image() if has_image else None,
        dx_mm=float(getattr(acc, "dx_mm", 0.0)),
        dy_mm=float(getattr(acc, "dy_mm", 0.0)),
        is_preview=acc.is_preview,
        done=False,
    )


def progressive_job(
    make_iter: Callable[[CancelToken], Iterable[ProgressiveAccumulator]],
) -> Callable[[JobContext], None]:
    """Job fn that reports every accumulator the iterator yields into ``ctx.report``."""

    def job(ctx: JobContext) -> None:
        it = iter(make_iter(ctx.token))
        last = 0.0
        try:
            while not ctx.checkpoint():
                try:
                    acc = next(it)
                except StopIteration:
                    return
                upd = _snapshot(acc, ctx)
                share = (
                    upd.progress * PREVIEW_SHARE
                    if upd.is_preview
                    else PREVIEW_SHARE + (1 - PREVIEW_SHARE) * upd.progress
                )
                last = max(last, min(share, 1.0))
                ctx.report(
                    last,
                    n_done=upd.n_done,
                    n_total=upd.n_total,
                    image=upd.image,
                    dx_mm=upd.dx_mm,
                    dy_mm=upd.dy_mm,
                    is_preview=upd.is_preview,
                    warnings=tuple(dict.fromkeys(getattr(acc, "warnings", ()))),
                )
        finally:
            close = getattr(it, "close", None)
            if close is not None:
                close()

    return job
