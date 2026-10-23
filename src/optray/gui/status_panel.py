"""Status strip: cache state with elapsed time, LED/mask job progress, and a cancel button.

``poll()`` only reads ``session.cache_status()`` (a cheap getter), so the owner can call it from a GUI
timer without ever blocking the GUI thread. Progress updates arrive from worker threads through
``report_progress``, which queues them onto the GUI thread. Cancel calls
``session.cancel(generation, kind)`` (v1.12: a bare ``cancel(gen)`` skips the laser build).
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import CacheStatus, ProgressUpdate, SessionProtocol

_STATE_TEXT = {
    "idle": "Idle",
    "building_preview": "Building preview",
    "preview_ready": "Preview ready",
    "building_full": "Building full grid",
    "ready": "Ready",
    "failed": "Build failed",
    "cancelled": "Build cancelled",
}
_BUSY_STATES = frozenset({"building_preview", "preview_ready", "building_full"})
_JOB_NAME = {"cache": "Cache", "led": "LED section", "mask": "Mask imaging"}


class StatusPanel(QtWidgets.QWidget):
    _update_queued = QtCore.Signal(object)  # ProgressUpdate from any thread -> GUI thread

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._cache: CacheStatus | None = None
        # newest non-terminal update per job kind; the last entry is the one shown and the one Cancel acts on
        self._jobs: dict[str, ProgressUpdate] = {}
        self._terminal_text = ""

        self.cache_label = QtWidgets.QLabel()
        self.cache_label.setAccessibleName("Cache state")
        self.job_label = QtWidgets.QLabel()
        self.job_label.setAccessibleName("Job state")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setMaximumWidth(180)
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Job progress")
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setAccessibleName("Cancel running job")
        self.cancel_button.clicked.connect(self.cancel)

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 6, 0)
        for w in (self.cache_label, self.job_label, self.bar, self.cancel_button):
            lay.addWidget(w)
        lay.addStretch(1)
        self._update_queued.connect(self._apply_update)
        self._render()

    # -- session ----------------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        if session is not self._session:  # re-attaching the same session must not drop a running job
            self._jobs.clear()
            self._terminal_text = ""
        self._session = session
        self.poll()

    def poll(self) -> None:
        """Re-read the cache state and drop jobs a setter superseded. Never waits for the engine."""
        session = self._session
        if session is None:
            return
        self._prune_stale()
        try:
            self._cache = session.cache_status()
        except Exception as exc:  # noqa: BLE001 - a status strip must not take the window down
            self.cache_label.setText(f"Cache: unavailable ({exc})")
            return
        self._render()

    # -- progress -------------------------------------------------------------------
    def report_progress(self, update: ProgressUpdate) -> None:
        """Thread-safe: callable from an engine worker (the queued signal hops to the GUI thread)."""
        self._update_queued.emit(update)

    def _apply_update(self, update: ProgressUpdate) -> None:
        session = self._session
        if session is not None and update.generation < session.generation and not update.done:
            return  # a superseded job
        current = self._jobs.get(update.kind)
        if current is not None and update.generation < current.generation:
            return
        name = _JOB_NAME.get(update.kind, update.kind)
        self._jobs.pop(update.kind, None)  # re-inserting makes this kind the newest (shown) job
        if update.done:
            if update.failed:
                self._terminal_text = f"{name} failed: {update.message}"
            elif update.cancelled:
                self._terminal_text = f"{name} cancelled"
            else:
                self._terminal_text = f"{name} done"
        else:
            self._jobs[update.kind] = update
        self._render()

    def _prune_stale(self) -> None:
        """A setter bumps the generation and supersedes the running jobs; their terminal update may never
        arrive (e.g. the LED feed drops it), so the panel drops them itself."""
        session = self._session
        if session is None or not self._jobs:
            return
        gen = session.generation
        stale = [k for k, u in self._jobs.items() if u.generation < gen]
        for k in stale:
            del self._jobs[k]
        if stale and not self._jobs:
            self._terminal_text = ""

    @property
    def _shown_job(self) -> ProgressUpdate | None:
        return next(reversed(self._jobs.values()), None)

    # -- cancel ----------------------------------------------------------------------
    def cancel(self) -> None:
        """``cancel(job.generation, job.kind)`` for the job shown, else ``cancel(gen, "cache")`` for the
        generation of the cache status shown."""
        session = self._session
        if session is None:
            return
        self._prune_stale()
        job = self._shown_job
        if job is not None:
            gen, kind = job.generation, job.kind
        elif self._cache is not None and self._cache.state in _BUSY_STATES:
            gen, kind = self._cache.generation, "cache"
        else:
            return
        session.cancel(gen, kind)

    @property
    def can_cancel(self) -> bool:
        return bool(self._jobs) or (self._cache is not None and self._cache.state in _BUSY_STATES)

    # -- view ------------------------------------------------------------------------------
    def _render(self) -> None:
        c = self._cache
        if c is None:
            self.cache_label.setText("Cache: no session")
        else:
            text = f"Cache: {_STATE_TEXT.get(c.state, c.state)}"
            if c.state != "idle":
                text += f", {c.elapsed_s:.2f} s"
            if c.message and c.state in ("failed", "idle"):
                text += f" ({c.message})"
            self.cache_label.setText(text)
        job = self._shown_job
        if job is None:
            self.job_label.setText(self._terminal_text)
            self.bar.setValue(0)
        else:
            name = _JOB_NAME.get(job.kind, job.kind)
            tier = " (preview)" if job.is_preview else ""
            more = f" (+{len(self._jobs) - 1} more)" if len(self._jobs) > 1 else ""
            self.job_label.setText(f"{name}{tier} {job.n_done}/{job.n_total}{more}")
            self.bar.setValue(round(min(max(job.progress, 0.0), 1.0) * self.bar.maximum()))
        self.bar.setVisible(job is not None)
        self.cancel_button.setEnabled(self.can_cancel)
