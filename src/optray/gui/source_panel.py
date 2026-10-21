"""Light-source panel (plan M5/M7, AC-12 GUI round trip, AC-22 ZMX defaults), contract v1.

Edits the session source directly: every widget change builds a frozen ``LaserSource`` /
``LedSource`` and calls ``session.set_source`` (no Apply button). Widgets carry the objectNames
listed in ``ccr/ac12-sources.md``. Presets are injected (``presets=``) so this module does not
depend on ``sources/presets``. Wavelengths are entered in nm, stored in um (value / 1000).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import SessionProtocol, SourceDefaults
from optray.contracts.source_imaging_types import (
    LaserSource,
    LedSource,
    Source,
    SourcePreset,
    Spectrum,
)

_DECIMALS = 9
_FALLBACK_DISTANCE_MM = 100.0  # LED distance shown when the ZMX object is at infinity
_FALLBACK_W0_MM = 1.0
_MIN_EMITTER_MM = 1e-6  # an emitter of zero size is not a source
_FALLBACK_WL_UM = 0.55


def _spin(
    name: str,
    lo: float,
    hi: float,
    value: float,
    suffix: str = "",
    decimals: int = _DECIMALS,
) -> QtWidgets.QDoubleSpinBox:
    sb = QtWidgets.QDoubleSpinBox()
    sb.setObjectName(name)
    sb.setDecimals(decimals)
    sb.setRange(lo, hi)
    sb.setValue(value)
    sb.setSuffix(suffix)
    sb.setKeyboardTracking(False)
    sb.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
    sb.setAccelerated(True)
    return sb


def _combo(name: str, items: Sequence[tuple[str, str]]) -> QtWidgets.QComboBox:
    cb = QtWidgets.QComboBox()
    cb.setObjectName(name)
    for text, data in items:
        cb.addItem(text, data)
    return cb


class SourcePanel(QtWidgets.QWidget):
    """Laser / LED source form bound to ``SessionProtocol.set_source``."""

    source_pushed = QtCore.Signal(object)  # the Source just sent to the session

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        presets: Sequence[SourcePreset] = (),
    ) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._defaults: SourceDefaults | None = None
        self._loading = False
        self._presets = tuple(presets)
        self._w0_ratio = 1.0  # y/x of a loaded anisotropic laser, kept when the (isotropic) widgets are edited
        self._m2_ratio = 1.0
        self._build()

    # -- construction -----------------------------------------------------
    def _build(self) -> None:
        self.kind = _combo("source_kind", [("Laser (Gaussian, M²)", "laser"), ("LED (incoherent)", "led")])
        self.preset = _combo("source_preset", [("Custom", "")])
        for i, p in enumerate(self._presets):
            self.preset.addItem(p.name, i)
            self.preset.setItemData(self.preset.count() - 1, p.provenance, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.preset.setVisible(bool(self._presets))
        self.reset_btn = QtWidgets.QPushButton("Reset to ZMX defaults")
        self.reset_btn.setObjectName("source_reset")
        self.reset_btn.setToolTip("Laser at the ZMX primary wavelength, beam diameter = ENPD")

        # laser
        self.laser_wl = _spin("laser_wl_nm", 100.0, 20000.0, _FALLBACK_WL_UM * 1000.0, " nm")
        self.laser_w0 = _spin("laser_w0_mm", 1e-6, 1e4, _FALLBACK_W0_MM, " mm")
        self.laser_d = _spin("laser_diameter_mm", 2e-6, 2e4, 2 * _FALLBACK_W0_MM, " mm")
        self.laser_d.setToolTip("1/e² beam diameter at the waist (= 2 w0)")
        self.laser_waist = _spin("laser_waist_mm", -1e7, 1e7, 0.0, " mm")
        self.laser_waist.setToolTip("Waist position s (0 = SURF 1 vertex, negative = upstream)")
        self.laser_m2 = _spin("laser_m2", 1.0, 1000.0, 1.0)
        laser_page = QtWidgets.QWidget()
        lf = QtWidgets.QFormLayout(laser_page)
        lf.addRow("Wavelength", self.laser_wl)
        lf.addRow("Waist radius w0", self.laser_w0)
        lf.addRow("Beam diameter 2·w0", self.laser_d)
        lf.addRow("Waist position s", self.laser_waist)
        lf.addRow("M²", self.laser_m2)

        # led
        self.led_x = _spin("led_emitter_x_mm", _MIN_EMITTER_MM, 1e4, 1.0, " mm")
        self.led_y = _spin("led_emitter_y_mm", _MIN_EMITTER_MM, 1e4, 1.0, " mm")
        self.led_center = _spin("led_center_nm", 100.0, 20000.0, 530.0, " nm")
        self.led_fwhm = _spin("led_fwhm_nm", 0.0, 5000.0, 30.0, " nm")
        self.led_pattern = _combo("led_pattern", [("Lambertian cos^m θ", "lambertian"), ("Gaussian", "gaussian")])
        self.led_param = _spin("led_pattern_param", 0.0, 1e4, 1.0)
        self.led_param_label = QtWidgets.QLabel()
        self.led_illum = _combo("led_illumination", [("Direct", "direct"), ("Köhler", "kohler")])
        self.led_f = _spin("led_f_condenser_mm", 1e-3, 1e6, 100.0, " mm")
        self.led_dist = _spin("led_distance_mm", 1e-3, 1e9, _FALLBACK_DISTANCE_MM, " mm")
        self.led_dist.setToolTip("Emitter to SURF 1 vertex; shared with the session object distance")
        led_page = QtWidgets.QWidget()
        df = QtWidgets.QFormLayout(led_page)
        df.addRow("Emitter size X", self.led_x)
        df.addRow("Emitter size Y", self.led_y)
        df.addRow("Centre wavelength", self.led_center)
        df.addRow("FWHM", self.led_fwhm)
        df.addRow("Emission pattern", self.led_pattern)
        df.addRow(self.led_param_label, self.led_param)
        df.addRow("Illumination", self.led_illum)
        df.addRow("Condenser f", self.led_f)
        df.addRow("Distance to V1", self.led_dist)

        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(laser_page)
        self.stack.addWidget(led_page)

        root = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QFormLayout()
        head.addRow("Source", self.kind)
        if self._presets:
            head.addRow("Preset", self.preset)
        root.addLayout(head)
        root.addWidget(self.stack)
        root.addWidget(self.reset_btn)
        root.addStretch(1)

        for sb in (self.laser_wl, self.laser_waist, self.laser_m2, self.led_x, self.led_y,
                   self.led_center, self.led_fwhm, self.led_param, self.led_f, self.led_dist):
            sb.valueChanged.connect(self._edited)
        self.laser_w0.valueChanged.connect(self._w0_edited)
        self.laser_d.valueChanged.connect(self._d_edited)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.led_pattern.currentIndexChanged.connect(self._pattern_changed)
        self.led_illum.currentIndexChanged.connect(self._illum_changed)
        self.preset.currentIndexChanged.connect(self._preset_chosen)
        self.reset_btn.clicked.connect(self._reset_defaults)
        self._pattern_changed()
        self._illum_changed()
        self.reset_btn.setEnabled(False)

    # -- session ----------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        self._session = session
        self.refresh()

    def refresh(self) -> None:
        """Re-read the session; show its source, else the ZMX defaults (no push)."""
        s = self._session
        if s is None:
            return
        self._defaults = s.zmx_defaults()
        self.reset_btn.setEnabled(self._defaults is not None)
        src = s.source
        self._loading = True
        try:
            self._w0_ratio = self._m2_ratio = 1.0
            self._seed_from_defaults()
            if isinstance(src, LaserSource | LedSource):
                self._load(src)
        finally:
            self._loading = False

    def _seed_from_defaults(self) -> None:
        d = self._defaults
        if d is None:
            return
        self.laser_wl.setValue(d.wl_um * 1000.0)
        self.led_center.setValue(d.wl_um * 1000.0)
        if d.beam_diameter_mm is not None and d.beam_diameter_mm > 0:
            self._set_w0(d.beam_diameter_mm / 2.0)
        if math.isfinite(d.object_distance_mm) and d.object_distance_mm > 0:
            self.led_dist.setValue(d.object_distance_mm)

    def _set_w0(self, w0: float) -> None:
        for sb, v in ((self.laser_w0, w0), (self.laser_d, 2.0 * w0)):
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)

    def _load(self, src: LaserSource | LedSource) -> None:
        """Fill the widgets from ``src``. Caller holds ``_loading``."""
        if isinstance(src, LaserSource):
            self.kind.setCurrentIndex(self.kind.findData("laser"))
            self.laser_wl.setValue(src.wl_um * 1000.0)
            self._set_w0(src.w0_mm[0])
            self.laser_waist.setValue(src.waist_s_mm)
            self.laser_m2.setValue(src.m2[0])
            self._w0_ratio = src.w0_mm[1] / src.w0_mm[0] if src.w0_mm[0] > 0 else 1.0
            self._m2_ratio = src.m2[1] / src.m2[0] if src.m2[0] > 0 else 1.0
        else:
            self.kind.setCurrentIndex(self.kind.findData("led"))
            self.led_x.setValue(src.emitter_mm[0])
            self.led_y.setValue(src.emitter_mm[1])
            self.led_center.setValue(src.spectrum.center_um * 1000.0)
            self.led_fwhm.setValue(src.spectrum.fwhm_um * 1000.0)
            self.led_pattern.setCurrentIndex(self.led_pattern.findData(src.pattern))
            self.led_param.setValue(src.pattern_param)
            self.led_illum.setCurrentIndex(self.led_illum.findData(src.illumination))
            if src.f_condenser_mm is not None:
                self.led_f.setValue(src.f_condenser_mm)
            if math.isfinite(src.distance_mm) and src.distance_mm > 0:
                self.led_dist.setValue(src.distance_mm)
        self.stack.setCurrentIndex(0 if isinstance(src, LaserSource) else 1)

    # -- widgets -> source ------------------------------------------------
    def current_source(self) -> Source:
        if self.kind.currentData() == "laser":
            w0 = self.laser_w0.value()
            m2 = self.laser_m2.value()
            return LaserSource(
                wl_um=self.laser_wl.value() / 1000.0,
                w0_mm=(w0, w0 * self._w0_ratio),
                waist_s_mm=self.laser_waist.value(),
                m2=(m2, m2 * self._m2_ratio),
            )
        kohler = self.led_illum.currentData() == "kohler"
        return LedSource(
            emitter_mm=(self.led_x.value(), self.led_y.value()),
            spectrum=Spectrum(center_um=self.led_center.value() / 1000.0, fwhm_um=self.led_fwhm.value() / 1000.0),
            pattern=self.led_pattern.currentData(),
            pattern_param=self.led_param.value(),
            distance_mm=self.led_dist.value(),
            illumination="kohler" if kohler else "direct",
            f_condenser_mm=self.led_f.value() if kohler else None,
        )

    def _push(self) -> None:
        if self._loading or self._session is None:
            return
        src = self.current_source()
        self._session.set_source(src)
        self.source_pushed.emit(src)

    def _edited(self) -> None:
        self._mark_custom()
        self._push()

    def _w0_edited(self, v: float) -> None:
        self.laser_d.blockSignals(True)
        self.laser_d.setValue(2.0 * v)
        self.laser_d.blockSignals(False)
        self._edited()

    def _d_edited(self, v: float) -> None:
        self.laser_w0.blockSignals(True)
        self.laser_w0.setValue(v / 2.0)
        self.laser_w0.blockSignals(False)
        self._edited()

    def _mark_custom(self) -> None:
        if self.preset.currentIndex() != 0 and not self._loading:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)

    def _kind_changed(self) -> None:
        self.stack.setCurrentIndex(0 if self.kind.currentData() == "laser" else 1)
        self._edited()

    def _pattern_changed(self) -> None:
        lamb = self.led_pattern.currentData() == "lambertian"
        self.led_param_label.setText("Exponent m" if lamb else "Divergence θ (rad)")
        self._edited()

    def _illum_changed(self) -> None:
        self.led_f.setEnabled(self.led_illum.currentData() == "kohler")
        self._edited()

    def _preset_chosen(self) -> None:
        idx = self.preset.currentData()
        if idx in (None, "") or self._session is None:
            return
        src = self._presets[idx].source
        if isinstance(src, LaserSource | LedSource):
            self._loading = True
            try:
                self._load(src)
            finally:
                self._loading = False
            self._session.set_source(src)
            self.source_pushed.emit(src)

    def _reset_defaults(self) -> None:
        d = self._defaults
        if d is None or self._session is None:
            return
        self._loading = True
        try:
            self.kind.setCurrentIndex(self.kind.findData("laser"))
            self.stack.setCurrentIndex(0)
            self._seed_from_defaults()
            self.laser_waist.setValue(0.0)
            self.laser_m2.setValue(1.0)
            self._w0_ratio = self._m2_ratio = 1.0
            self.preset.setCurrentIndex(0)
        finally:
            self._loading = False
        self._push()
