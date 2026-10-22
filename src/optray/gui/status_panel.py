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
        self._job: ProgressUpdate | None = None  # newest non-terminal update; None when no job is running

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
            self._job = None
            self.job_label.clear()
        self._session = session
        self.poll()

    def poll(self) -> None:
        """Re-read the cache state. Never waits for the engine."""
        session = self._session
        if session is None:
            return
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
        if self._job is not None and update.generation < self._job.generation:
            return
        name = _JOB_NAME.get(update.kind, update.kind)
        if update.done:
            self._job = None
            if update.failed:
                text = f"{name} failed: {update.message}"
            elif update.cancelled:
                text = f"{name} cancelled"
            else:
                text = f"{name} done"
            self.job_label.setText(text)
            self.bar.setValue(self.bar.maximum() if not (update.failed or update.cancelled) else 0)
        else:
            self._job = update
            tier = " (preview)" if update.is_preview else ""
            self.job_label.setText(f"{name}{tier} {update.n_done}/{update.n_total}")
            self.bar.setValue(round(min(max(update.progress, 0.0), 1.0) * self.bar.maximum()))
        self._render()

    # -- cancel ----------------------------------------------------------------------
    def cancel(self) -> None:
        """``cancel(job.generation, job.kind)`` for the running job, else ``cancel(gen, "cache")`` for the
        generation of the cache status shown."""
        session = self._session
        if session is None:
            return
        if self._job is not None:
            gen, kind = self._job.generation, self._job.kind
        elif self._cache is not None and self._cache.state in _BUSY_STATES:
            gen, kind = self._cache.generation, "cache"
        else:
            return
        session.cancel(gen, kind)

    @property
    def can_cancel(self) -> bool:
        return self._job is not None or (self._cache is not None and self._cache.state in _BUSY_STATES)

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
        self.bar.setVisible(self._job is not None)
        self.cancel_button.setEnabled(self.can_cancel)
