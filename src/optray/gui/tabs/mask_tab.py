"""Mask-imaging tab (plan M7 mask tab, AC-17 GUI path, AC-19), contract v1.

Opens an image file through an injected loader (``load_mask(path, width_mm) -> Mask``), starts
``SessionProtocol.start_mask_imaging`` and shows the progressively refined image with a progress
bar and a cancel button. Session callbacks arrive on worker threads: the newest update is parked
in a slot and handed to the GUI thread through a queued signal, so a slow GUI never builds a
backlog (AC-19 responsiveness). Updates of a superseded job or of an older generation never
overwrite the display.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import ProgressUpdate, SessionProtocol
from optray.contracts.source_imaging_types import ABBE_POINTS_DEFAULT, LedSource, Mask, PointSource
from optray.contracts.wave_types import WaveWarning
from optray.imaging.gratings import grating_mask
from optray.imaging.usaf import usaf_layout, usaf_mask

LoadMask = Callable[[Path, float], Mask]

_PROGRESS_STEPS = 1000
_CANCEL_WATCHDOG_MS = 2000  # a session that never reports "cancelled" must not leave the tab running
_DEFAULT_WIDTH_MM = 5.0
_BUILTIN_PX = 512  # built-in masks fill a square window of this many pixels
_USAF_GROUPS = 3  # consecutive groups on a built-in USAF target
_USAF_G_MIN, _USAF_G_MAX = -2, 7
_GRATING_PERIODS_DEFAULT = 8
N_PERIODS_MAX = 128  # grating_mask uses 8 px/period: 128 periods = 1024^2 px (8 MB), cheap on the GUI thread
_OUT_S_LIMIT_MM = 1e6  # the out_s spin range
_GENERATION_POLL_MS = 200
OBJECT_DISTANCE_LABEL = "Object distance"  # row on the laser page of the Source dock (gui-source)
INFINITE_DISTANCE_MESSAGE = (
    "물체 거리가 무한대입니다. 마스크 결상에는 유한한 물체 거리가 필요합니다. "
    f"Source 패널의 {OBJECT_DISTANCE_LABEL}에서 ∞를 해제하고 거리를 입력하세요."
)
_INFINITY_MARKER = "object plane is at infinity"  # imager.mask_plane_s's ValueError
BUILTIN_USAF = "USAF 1951"
BUILTIN_SIN_AMP = "격자 (진폭 정현)"
BUILTIN_SIN_INT = "격자 (세기 정현)"
BUILTINS = (BUILTIN_USAF, BUILTIN_SIN_AMP, BUILTIN_SIN_INT)


def build_builtin_mask(kind: str, width_mm: float, n_periods: int = _GRATING_PERIODS_DEFAULT) -> Mask:
    """Built-in mask spanning ``width_mm``: a USAF target (the coarsest run of 3 groups that fits) padded with clear
    background to a square window, or a sinusoidal grating of ``n_periods`` periods across the width."""
    if not width_mm > 0.0:
        raise ValueError(f"마스크 폭은 0보다 커야 합니다: {width_mm}")
    if kind in (BUILTIN_SIN_AMP, BUILTIN_SIN_INT) and not 1 <= n_periods <= N_PERIODS_MAX:
        raise ValueError(f"격자 주기 수는 1~{N_PERIODS_MAX} 범위여야 합니다: {n_periods}")
    if kind == BUILTIN_USAF:
        dx = width_mm / _BUILTIN_PX
        for g0 in range(_USAF_G_MIN, _USAF_G_MAX):
            groups = range(g0, g0 + _USAF_GROUPS)
            if usaf_layout(groups, 2.0 * dx)[1] <= width_mm:
                break
        else:
            raise ValueError("마스크 폭이 너무 좁아 USAF 표적을 넣을 수 없습니다")
        m = usaf_mask(groups, dx)
        t = np.ones((_BUILTIN_PX, _BUILTIN_PX))  # clear background
        ny, nx = m.t.shape
        y0, x0 = (_BUILTIN_PX - ny) // 2, (_BUILTIN_PX - nx) // 2
        t[y0 : y0 + ny, x0 : x0 + nx] = m.t
        return Mask(t=t, dx_mm=dx, dy_mm=dx, periodic=False, name=f"USAF 1951 g{groups[0]}..{groups[-1]}")
    if kind in (BUILTIN_SIN_AMP, BUILTIN_SIN_INT):
        profile = "sin_amp" if kind == BUILTIN_SIN_AMP else "sin_int"
        return grating_mask(n_periods / width_mm, n_periods, profile)
    raise ValueError(f"알 수 없는 내장 마스크: {kind}")


_IMAGE_FILTER = "이미지 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;모든 파일 (*)"

_THEMES = {
    "dark": dict(bg="#14171c", fg="#c9d1d9"),
    "light": dict(bg="#fbfbfa", fg="#24292f"),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


class _ImagePlot(pg.PlotWidget):
    """Grey-scale image on a physical (mm) axis, centred on the optical axis."""

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._item = pg.ImageItem(axisOrder="row-major")
        self._item.setColorMap(pg.colormap.get("CET-L1"))
        self.addItem(self._item)
        self.setAspectLocked(True)
        self.invertY(True)  # row 0 on top, like an image
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.setTitle(title)
        self.setLabel("bottom", "x (mm)")
        self.setLabel("left", "y (mm)")
        self.setMinimumSize(180, 160)
        self._shape: tuple[int, int] | None = None
        self._apply_theme()

    def _apply_theme(self) -> None:
        t = _THEMES["dark" if _is_dark(self) else "light"]
        self.setBackground(t["bg"])
        for ax in ("bottom", "left"):
            a = self.getAxis(ax)
            a.setPen(pg.mkPen(t["fg"]))
            a.setTextPen(pg.mkPen(t["fg"]))
        self.setTitle(self._title, color=t["fg"])

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_item"):
            self._apply_theme()
        super().changeEvent(e)

    def set_image(self, img: np.ndarray | None, dx_mm: float, dy_mm: float) -> None:
        if img is None or img.size == 0:
            self._item.clear()
            self._shape = None
            return
        ny, nx = img.shape[:2]
        self._item.setImage(
            np.ascontiguousarray(img, dtype=np.float32),
            autoLevels=False,
            levels=(0.0, max(float(np.nanmax(img)), 1e-30)),
        )
        w, h = nx * dx_mm, ny * dy_mm
        self._item.setRect(QtCore.QRectF(-w / 2, -h / 2, w, h))
        if self._shape != (ny, nx):
            self._shape = (ny, nx)
            self.autoRange()

    def rescale(self, dx_mm: float, dy_mm: float) -> None:
        """Change the physical pixel pitch of the shown image without touching its pixels."""
        if self._shape is None:
            return
        ny, nx = self._shape
        w, h = nx * dx_mm, ny * dy_mm
        self._item.setRect(QtCore.QRectF(-w / 2, -h / 2, w, h))
        self.autoRange()

    def image_shape(self) -> tuple[int, int] | None:
        return self._shape


class MaskTab(QtWidgets.QWidget):
    """``SessionPanel`` for mask imaging. Bind the loader: ``partial(MaskTab, load_mask=load_mask)``."""

    _update_ready = QtCore.Signal()  # worker thread -> GUI thread (queued)
    job_finished = QtCore.Signal(bool)  # True when the job ended cancelled
    progress_updated = QtCore.Signal(object)  # every ProgressUpdate of the current mask job (status panel)
    job_failed = QtCore.Signal(str)  # reason of a job that raised (emitted before job_finished(False))

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, load_mask: LoadMask | None = None) -> None:
        super().__init__(parent)
        self._load_mask = load_mask
        self._session: SessionProtocol | None = None
        self._mask: Mask | None = None
        self._mask_src: tuple[str, str] | None = None  # ("builtin", kind) | ("file", path); None = caller-built
        self._token = 0  # identifies the current job; callbacks of older jobs are ignored
        self._job_gen: int | None = None
        self._running = False
        self._t_start = 0.0
        self._lock = threading.Lock()
        self._pending: tuple[int, ProgressUpdate] | None = None
        self._last_image: np.ndarray | None = None
        self._watchdog = QtCore.QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.timeout.connect(self._on_cancel_timeout)
        self._last_gen: int | None = None
        self._gen_timer = QtCore.QTimer(self)  # a cheap getter poll: out_s must follow source/distance/range edits
        self._gen_timer.setInterval(_GENERATION_POLL_MS)
        self._gen_timer.timeout.connect(self._poll_generation)

        # -- controls
        self._path_edit = QtWidgets.QLineEdit()
        self._path_edit.setReadOnly(True)
        self._path_edit.setPlaceholderText("마스크 이미지 파일을 여세요")
        self._open_btn = QtWidgets.QPushButton("열기...")
        self._width = self._spin(0.001, 1e4, _DEFAULT_WIDTH_MM, 3, " mm")
        self._out_s = self._spin(-1e6, 1e6, 0.0, 3, " mm")
        self._out_s_auto = True  # follows session.paraxial().image_s_mm until the user types a value
        self._image_plane_btn = QtWidgets.QPushButton("근축 상면")
        self._builtin = QtWidgets.QComboBox()
        self._builtin.addItems(BUILTINS)
        self._periods = QtWidgets.QSpinBox()
        self._periods.setRange(1, N_PERIODS_MAX)
        self._periods.setToolTip(f"최대 {N_PERIODS_MAX} 주기 (주기당 8 픽셀)")
        self._periods.setValue(_GRATING_PERIODS_DEFAULT)
        self._periods.setSuffix(" 주기")
        self._builtin_btn = QtWidgets.QPushButton("내장 마스크 생성")
        self._n_points = QtWidgets.QSpinBox()
        self._n_points.setRange(1, 100_000)
        self._n_points.setValue(ABBE_POINTS_DEFAULT)
        self._start_btn = QtWidgets.QPushButton("결상 시작")
        self._cancel_btn = QtWidgets.QPushButton("취소")
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, _PROGRESS_STEPS)
        self._progress.setTextVisible(True)
        self._status = QtWidgets.QLabel("세션 없음")
        self._status.setWordWrap(True)
        self._warn_label = QtWidgets.QLabel()
        self._warn_label.setWordWrap(True)
        self._warn_label.setStyleSheet("color: #b26a00;")
        self._warn_label.setVisible(False)
        self._warnings: list[WaveWarning] = []
        self._mask_plot = _ImagePlot("마스크 |t|²")
        self._image_plot = _ImagePlot("결상 세기")

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self._path_edit, 1)
        row.addWidget(self._open_btn)
        form.addRow("파일", row)
        form.addRow("마스크 폭", self._width)
        brow = QtWidgets.QHBoxLayout()
        brow.addWidget(self._builtin, 1)
        brow.addWidget(self._periods)
        brow.addWidget(self._builtin_btn)
        form.addRow("내장", brow)
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self._out_s, 1)
        srow.addWidget(self._image_plane_btn)
        form.addRow("출력 위치 s", srow)
        form.addRow("Abbe 점 수", self._n_points)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self._start_btn)
        buttons.addWidget(self._cancel_btn)
        plots = QtWidgets.QHBoxLayout()
        plots.addWidget(self._mask_plot, 1)
        plots.addWidget(self._image_plot, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(self._progress)
        lay.addWidget(self._status)
        lay.addWidget(self._warn_label)
        lay.addLayout(plots, 1)

        self._open_btn.clicked.connect(self._on_open_clicked)
        self._start_btn.clicked.connect(self.start)
        self._builtin_btn.clicked.connect(lambda: self.build_builtin(self._builtin.currentText()))
        self._builtin.currentTextChanged.connect(lambda _k: self._refresh_enabled())
        self._out_s.valueChanged.connect(self._on_out_s_edited)
        self._width.valueChanged.connect(self._on_width_changed)
        self._periods.valueChanged.connect(self._on_periods_changed)
        self._image_plane_btn.clicked.connect(self.use_paraxial_image_plane)
        self._cancel_btn.clicked.connect(self.cancel)
        self._update_ready.connect(self._drain, QtCore.Qt.ConnectionType.QueuedConnection)
        self._refresh_enabled()

    @staticmethod
    def _spin(lo: float, hi: float, value: float, decimals: int, suffix: str) -> QtWidgets.QDoubleSpinBox:
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setValue(value)
        s.setSuffix(suffix)
        return s

    # -- SessionPanel ---------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session; a job running on the previous one is cancelled."""
        was_running = self._running
        if was_running:
            self.cancel()
        self._invalidate_job()
        self._session = session
        self._last_gen = session.generation
        self._gen_timer.start()
        if self._out_s_auto:
            self._apply_image_plane()
        self._image_plot.set_image(None, 1.0, 1.0)
        self._progress.setValue(0)
        self._set_status("준비됨" if self._mask is not None else "마스크 파일을 여세요")
        self._refresh_enabled()
        if was_running:  # listeners (status panel) must see the end of the job that was running
            self._emit_cleared()
            self.job_finished.emit(True)

    # -- public API (also used by tests) --------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def mask(self) -> Mask | None:
        return self._mask

    def set_mask_width_mm(self, width_mm: float) -> None:
        self._width.setValue(width_mm)

    def set_out_s_mm(self, s_mm: float) -> None:
        self._out_s.setValue(s_mm)  # a typed value: stops following the paraxial image plane

    def out_s_mm(self) -> float:
        return float(self._out_s.value())

    def refresh_image_plane(self) -> None:
        """Follow the session after a source / object-distance / range change. Never touches a running
        job's display: only the auto out_s and (when idle) the infinite-distance hint."""
        if self._out_s_auto:
            self._apply_image_plane()
        if not self._running and self._mask is not None:
            problem = self._distance_problem()
            if problem:
                self._set_status(problem, error=True)

    def _poll_generation(self) -> None:
        session = self._session
        if session is None:
            return
        gen = session.generation
        if gen != self._last_gen:
            self._last_gen = gen
            self.refresh_image_plane()

    def _distance_problem(self) -> str | None:
        """A laser / plane-wave lit mask sits at the ZMX object plane: it must be finite."""
        session = self._session
        if session is None or isinstance(session.source, LedSource | PointSource):
            return None  # these carry their own finite distance
        try:
            d = float(session.paraxial().object_distance_mm)
        except Exception:  # no usable lens: the job itself will report why
            return None
        return None if math.isfinite(d) else INFINITE_DISTANCE_MESSAGE

    def use_paraxial_image_plane(self) -> bool:
        """Set the output plane to the paraxial image position and follow it again."""
        self._out_s_auto = True
        return self._apply_image_plane()

    def set_n_periods(self, n: int) -> None:
        self._periods.setValue(n)

    def build_builtin(self, kind: str) -> bool:
        """Build a USAF / grating mask spanning the current width. False (and why) on failure."""
        try:
            mask = build_builtin_mask(kind, float(self._width.value()), int(self._periods.value()))
        except ValueError as exc:
            self._set_status(f"내장 마스크 실패: {exc}", error=True)
            return False
        self.set_mask(mask)
        self._mask_src = ("builtin", kind)
        return True

    def set_n_points(self, n: int) -> None:
        self._n_points.setValue(n)

    def set_mask(self, mask: Mask) -> None:
        """Use an already-built mask (e.g. a grating) instead of a file."""
        self._mask = mask
        self._mask_src = None
        t = np.abs(np.asarray(mask.t)) ** 2
        self._mask_plot.set_image(t, mask.dx_mm, mask.dy_mm)
        self._path_edit.setText(mask.name)
        self._set_status(f"마스크 {t.shape[1]}×{t.shape[0]} 픽셀 준비됨")
        self._refresh_enabled()

    def _on_width_changed(self, width_mm: float) -> None:
        """The mask in use always follows the width box: built-ins are rebuilt, other masks rescaled."""
        mask, src = self._mask, self._mask_src
        if mask is None or self._running:
            return
        if src is not None and src[0] == "builtin":
            if not self.build_builtin(src[1]):  # the old-scale mask must not stay in use
                self._mask = None
                self._refresh_enabled()
            return
        cur = mask.t.shape[1] * mask.dx_mm
        f = width_mm / cur
        if f == 1.0:
            return
        self._mask = dataclasses.replace(mask, dx_mm=mask.dx_mm * f, dy_mm=mask.dy_mm * f)
        self._mask_plot.rescale(self._mask.dx_mm, self._mask.dy_mm)
        self._set_status(f"마스크 폭 {width_mm:g} mm 로 조정됨")

    def _on_periods_changed(self, _n: int) -> None:
        src = self._mask_src
        if (
            self._mask is not None
            and not self._running
            and src is not None
            and src[0] == "builtin"
            and src[1] != BUILTIN_USAF
        ):
            self.build_builtin(src[1])

    def load_file(self, path: Path | str) -> bool:
        """Load an image through the injected loader. Returns False (and shows why) on failure."""
        if self._load_mask is None:
            self._set_status("마스크 로더가 연결되지 않았습니다", error=True)
            return False
        p = Path(path)
        try:
            mask = self._load_mask(p, float(self._width.value()))
        except Exception as exc:  # loader errors are user-facing (bad file, bad format)
            self._set_status(f"불러오기 실패: {exc}", error=True)
            return False
        self.set_mask(mask)
        self._path_edit.setText(str(p))
        self._mask_src = ("file", str(p))
        return True

    def start(self) -> bool:
        """Start (or restart) progressive imaging. A running job is superseded by the session."""
        session, mask = self._session, self._mask
        if session is None or mask is None:
            return False
        problem = self._distance_problem()
        if problem:
            self._set_status(problem, error=True)
            return False
        self._invalidate_job()
        plane_note = ""
        if self._out_s_auto and not self._apply_image_plane():  # source or lens may have changed
            plane_note = "근축 상면을 알 수 없어 이전 값 사용 - "
        token = self._token
        self._running = True
        self._t_start = time.perf_counter()
        self._progress.setValue(0)
        self._image_plot.set_image(None, 1.0, 1.0)
        self._set_status(f"{plane_note}계산 시작...")
        self._refresh_enabled()

        def on_progress(upd: ProgressUpdate) -> None:  # worker thread
            self._post(token, upd)

        try:
            gen = session.start_mask_imaging(
                mask, float(self._out_s.value()), on_progress, n_points=int(self._n_points.value())
            )
        except Exception as exc:
            if token == self._token:
                self._running = False
                self._set_status(f"시작 실패: {exc}", error=True)
                self._refresh_enabled()
                self.progress_updated.emit(
                    ProgressUpdate(
                        "mask", session.generation, 0.0, 0, 0, None, 0.0, 0.0, False, True,
                        failed=True, message=f"{type(exc).__name__}: {exc}",
                    )
                )  # fmt: skip
                self.job_failed.emit(str(exc))
                self.job_finished.emit(False)
            return False
        if token == self._token:
            self._job_gen = gen
        return True

    def cancel(self) -> None:
        """Ask the session to cancel this job; the final ``cancelled`` update ends the run."""
        session = self._session
        if session is None or not self._running:
            return
        self._set_status("취소 중...")
        if self._job_gen is None:  # the id is unknown: cancel(None) would cancel every task of the session
            self._on_cancel_timeout()
            return
        self._watchdog.start(_CANCEL_WATCHDOG_MS)
        self._cancel_session_job(self._job_gen)

    def _cancel_session_job(self, generation: int) -> None:
        """The only place that talks to ``session.cancel``; kind="mask" spares same-generation LED jobs."""
        if self._session is not None:
            self._session.cancel(generation, "mask")

    def warnings(self) -> list[WaveWarning]:
        return list(self._warnings)

    def result_image(self) -> np.ndarray | None:
        return self._last_image

    def status_text(self) -> str:
        return self._status.text()

    # -- internals ------------------------------------------------------------
    def _apply_image_plane(self) -> bool:
        """Write the session's paraxial image s into the spin without marking it user-edited."""
        if self._session is None:
            return False
        try:
            s = float(self._session.paraxial().image_s_mm)
        except Exception:  # no usable lens yet: keep the current value
            return False
        if not np.isfinite(s) or abs(s) > _OUT_S_LIMIT_MM:
            return False
        self._out_s.blockSignals(True)
        self._out_s.setValue(s)
        self._out_s.blockSignals(False)
        return True

    def _on_out_s_edited(self, _value: float) -> None:
        self._out_s_auto = False

    def _emit_cleared(self, generation: int | None = None) -> None:
        """Terminal 'nothing running' update for the status panel (job dropped locally)."""
        if generation is None:
            generation = self._session.generation if self._session is not None else 0
        self.progress_updated.emit(
            ProgressUpdate("mask", generation, 0.0, 0, 0, None, 0.0, 0.0, False, True, cancelled=True)
        )

    def _on_cancel_timeout(self) -> None:
        """No final update arrived after a cancel request: give up on the job locally."""
        if not self._running:
            return
        gen = self._job_gen
        self._invalidate_job()
        if gen is not None:  # retry once: a stuck job must not keep burning background cores
            try:
                self._cancel_session_job(gen)
            except Exception:  # best effort
                pass
        self._emit_cleared()
        self._finish(True, "취소됨 (세션 응답 없음)")

    def _invalidate_job(self) -> None:
        self._watchdog.stop()
        with self._lock:
            self._token += 1
            self._pending = None
        self._job_gen = None
        self._running = False
        self._last_image = None
        self._set_warnings(())

    def _post(self, token: int, upd: ProgressUpdate) -> None:
        """Worker thread: park the newest update; only the first one after a drain emits."""
        with self._lock:
            if token != self._token:  # a late callback of a superseded job must not displace the current one
                return
            was_empty = self._pending is None
            prev = self._pending
            # keep an image-bearing estimate when a later heartbeat has none, but never drop final state
            if (
                prev is not None
                and prev[0] == token
                and upd.image is None
                and prev[1].image is not None
                and not upd.done
            ):
                upd = dataclasses.replace(
                    upd, image=prev[1].image, dx_mm=prev[1].dx_mm, dy_mm=prev[1].dy_mm, is_preview=prev[1].is_preview
                )
            self._pending = (token, upd)
        if was_empty:
            try:
                self._update_ready.emit()
            except RuntimeError:  # widget already deleted
                pass

    @QtCore.Slot()
    def _drain(self) -> None:
        with self._lock:
            item, self._pending = self._pending, None
        if item is None:
            return
        token, upd = item
        if token != self._token:
            return
        self.progress_updated.emit(upd)
        session = self._session
        stale = session is not None and upd.generation < session.generation
        note = " - 소스/격자가 바뀌어 이미지 갱신 중단, 다시 시작하세요" if stale else ""
        self._progress.setValue(round(min(max(upd.progress, 0.0), 1.0) * _PROGRESS_STEPS))
        if upd.image is not None and not stale:
            self._last_image = upd.image
            self._image_plot.set_image(upd.image, upd.dx_mm, upd.dy_mm)
        elapsed = time.perf_counter() - self._t_start
        tag = "미리보기" if upd.is_preview else "정밀"
        if upd.warnings:
            self._set_warnings(upd.warnings)
        if upd.failed:
            reason = upd.message or "원인 불명"
            if _INFINITY_MARKER in reason:
                reason = f"{INFINITE_DISTANCE_MESSAGE} ({reason})"
            self._finish(False, f"결상 실패: {reason}", error=True, reason=reason)
        elif upd.cancelled:
            self._finish(True, f"취소됨 ({upd.n_done}/{upd.n_total}, {elapsed:.1f} s)")
        elif upd.done:
            self._finish(False, f"완료: {upd.n_done}/{upd.n_total} 점, {elapsed:.1f} s{note}")
        else:
            self._set_status(f"{tag} {upd.progress * 100:.0f}% - {upd.n_done}/{upd.n_total} 점, {elapsed:.1f} s{note}")

    def _set_warnings(self, warnings: tuple[WaveWarning, ...] | list[WaveWarning]) -> None:
        seen: dict[WaveWarning, None] = dict.fromkeys(warnings)  # de-duplicated, arrival order
        self._warnings = list(seen)
        self._warn_label.setText("\n".join(f"경고 [{c}] {t}" for c, t in self._warnings))
        self._warn_label.setVisible(bool(self._warnings))

    def _finish(self, cancelled: bool, text: str, *, error: bool = False, reason: str = "") -> None:
        self._watchdog.stop()
        self._running = False
        self._set_status(text, error=error)
        self._refresh_enabled()
        if reason:
            self.job_failed.emit(reason)
        self.job_finished.emit(cancelled)

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self._status.setText(text)
        self._status.setStyleSheet("color: #d1243f;" if error else "")

    def _on_open_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "마스크 이미지 열기", "", _IMAGE_FILTER)
        if path:
            self.load_file(path)

    def _refresh_enabled(self) -> None:
        have = self._session is not None
        self._open_btn.setEnabled(not self._running)
        self._width.setEnabled(not self._running)
        self._builtin_btn.setEnabled(not self._running)
        # like the width box: an edit during a job would leave the mask in use at the old count
        self._periods.setEnabled(not self._running and self._builtin.currentText() != BUILTIN_USAF)
        self._image_plane_btn.setEnabled(self._session is not None)
        self._start_btn.setEnabled(have and self._mask is not None)
        self._start_btn.setText("다시 시작" if self._running else "결상 시작")
        self._cancel_btn.setEnabled(have and self._running)

    def closeEvent(self, e: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._running and self._session is not None and self._job_gen is not None:
            self._cancel_session_job(self._job_gen)
        self._gen_timer.stop()
        self._invalidate_job()
        super().closeEvent(e)
