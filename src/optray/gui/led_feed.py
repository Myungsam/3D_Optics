"""LED section feed (W6 gui-sections): one progressive ``start_led_section`` job shared by the section and
profile views (R3a L3).

``main_window`` creates one ``LedFeed(parent=...)``, hands it the session (``set_session``) and passes it to
every panel that has ``attach_led_feed``. With an LED source the views call ``request(s)`` instead of
``section_at`` (cursor move, refresh, session or source change):

- Requests are debounced (``DEBOUNCE_MS``); a job starts only when (``session.generation``, s clamped to
  ``s_range()``) differs from the newest job's key, so the two views following one cursor start one job.
- A new job supersedes the feed's previous one: the session cancels the previous LED job (same-kind
  supersession) and the feed drops every update that does not come from its newest job.
- Updates arrive on worker threads. The newest one is parked under a lock and handed to the GUI thread by a
  queued signal, so a burst of updates costs one redraw; an update without an image (heartbeat, terminal)
  keeps the parked image. An update older than ``session.generation`` is dropped and the feed restarts at
  its cursor (a setter ran meanwhile).
- A start that raises is reported as a ``failed`` terminal update.
- A job that ends cancelled or failed is forgotten (W7 L2): the next ``request`` at the same (generation, s)
  starts it again. The feed never restarts one by itself, so a persistent failure costs one try per request.

Signals (GUI thread): ``section_updated(SectionResult)``, the LED intensity at the s the job computed
(v1.13 ``ProgressUpdate.s_mm``, e.g. the session's clamp onto the LED cache floor; the requested s when None)
(``section_real.led_section_result``: ideal zeros, ideal radius NaN, no medium mask) with the update's
warnings; ``progress_updated(ProgressUpdate)``, every delivered update of the newest job (status panel).
The feed stops its own job with ``session.cancel(generation, "led")`` (v1.12): a bare ``cancel(gen)`` would also
stop a same-generation mask job. It does so when a new job supersedes it, when the source stops being an LED and
when the session is replaced.
"""

from __future__ import annotations

import dataclasses
import math
import threading
from functools import partial

from PySide6 import QtCore

from optray.contracts.engine_api import ProgressUpdate, SectionResult, SessionProtocol
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import LedSource
from optray.gui.adapters.section_real import led_section_result

DEBOUNCE_MS = 50  # an LED job costs a preview build; a drag starts one when the cursor rests
NO_ABCD_FOR_LED = "no ABCD reference for LED"

__all__ = ["DEBOUNCE_MS", "NO_ABCD_FOR_LED", "LedFeed"]


class LedFeed(QtCore.QObject):
    section_updated = QtCore.Signal(object)  # SectionResult
    progress_updated = QtCore.Signal(ProgressUpdate)
    _wake = QtCore.Signal()  # worker thread -> GUI thread hop

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._lock = threading.Lock()
        self._seq = 0  # id of the newest job; callbacks of older jobs are dropped (guarded by _lock)
        self._parked: ProgressUpdate | None = None  # newest undelivered update (guarded by _lock)
        self._key: tuple[int, float] | None = None  # (generation, s) of the newest job
        self._job_s = 0.0
        self._want_s: float | None = None
        self._result: SectionResult | None = None
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._start)
        self._wake.connect(self._deliver, QtCore.Qt.ConnectionType.QueuedConnection)

    # -- public API -----------------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session; a replacement forgets the old session's job and result."""
        if session is self._session:
            return
        self._cancel_job()
        with self._lock:
            self._seq += 1
            self._parked = None
        self._session = session
        self._key = None
        self._result = None

    def request(self, s_mm: float) -> None:
        """Ask for the LED section at ``s_mm`` (debounced; a no-op without an LED source)."""
        self._want_s = float(s_mm)
        self._timer.start()

    def result(self) -> SectionResult | None:
        """The newest LED section delivered for the current session (any generation; callers compare)."""
        return self._result

    # -- jobs -----------------------------------------------------------------------
    def _start(self) -> None:
        session, s = self._session, self._want_s
        if session is None or s is None:
            return
        if not isinstance(session.source, LedSource):
            self._cancel_job()  # the source changed under a running job
            return
        try:
            lo, hi = session.s_range()
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                s = min(max(s, lo), hi)
        except Exception:  # noqa: BLE001 - start_led_section reports the problem itself
            pass
        gen = session.generation
        if self._key == (gen, s):
            return
        self._cancel_job()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._parked = None
        self._key, self._job_s = (gen, s), s
        try:
            session.start_led_section(s, partial(self._on_progress, seq))
        except Exception as exc:  # noqa: BLE001 - shown by the views and the status panel, never raised
            self._key = None  # the next request retries (never by itself: no loop on a persistent failure)
            failed = ProgressUpdate(
                kind="led", generation=gen, progress=0.0, n_done=0, n_total=0, image=None, dx_mm=0.0, dy_mm=0.0,
                is_preview=False, done=True, failed=True, message=f"{type(exc).__name__}: {exc}",
            )  # fmt: skip
            self.progress_updated.emit(failed)

    def _cancel_job(self) -> None:
        """Stop the newest job of this feed (LED kind only) and forget it."""
        session, key = self._session, self._key
        self._key = None
        cancel = getattr(session, "cancel", None)
        if key is None or not callable(cancel):
            return
        try:
            cancel(key[0], "led")
        except Exception:  # noqa: BLE001 - stopping is best effort; the new job supersedes it anyway
            pass

    def _on_progress(self, seq: int, update: ProgressUpdate) -> None:
        """Worker thread: park the newest update of the newest job and wake the GUI thread once."""
        with self._lock:
            if seq != self._seq:
                return
            prev = self._parked
            if update.image is None and prev is not None and prev.image is not None:
                update = dataclasses.replace(
                    update, image=prev.image, dx_mm=prev.dx_mm, dy_mm=prev.dy_mm, is_preview=prev.is_preview
                )
            self._parked = update
        if prev is None:
            try:
                self._wake.emit()
            except RuntimeError:  # the feed was deleted while the job ran
                pass

    def _deliver(self) -> None:
        with self._lock:
            update, self._parked = self._parked, None
        session = self._session
        if update is None or session is None:
            return
        if update.generation < session.generation:  # a setter ran: restart at the cursor
            self._timer.start()
            return
        if update.done and (update.cancelled or update.failed):
            self._key = None  # W7 L2: the next request at this (generation, s) re-runs the job
        self.progress_updated.emit(update)
        if update.image is not None:
            s = update.s_mm if update.s_mm is not None else self._job_s  # v1.13: the s actually computed
            res = led_section_result(update, s, IDENTITY_FRAME)
            self._result = dataclasses.replace(res, warnings=update.warnings)
            self.section_updated.emit(self._result)
