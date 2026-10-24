"""Light-source panel (plan M5/M7, AC-12 GUI round trip, AC-22 ZMX defaults), contract v1.

Edits the session source directly: every widget change builds a frozen ``LaserSource`` /
``LedSource`` and calls ``session.set_source`` (no Apply button). Widgets carry the objectNames
listed in ``ccr/ac12-sources.md``. Presets are injected (``presets=``) so this module does not
depend on ``sources/presets``. Wavelengths are entered in nm, stored in um (value / 1000).

W6 additions: w0 and M² have independent x and y widgets (``laser_w0_y_mm`` / ``laser_m2_y``; a
"link" box makes y follow x until y is edited directly), the pattern parameter is remembered per
pattern, a source that fails ``validate_source`` is never pushed (``source_error`` shows why), and the
object distance written by the last ``set_source`` / ``set_object_distance`` (D12) is shown back in
``led_distance_mm`` and ``source_distance_note``.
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
_DEFAULT_PATTERN_PARAM = {"lambertian": 1.0, "gaussian": 0.3}


def validate_source(src: Source) -> str | None:
    """Reason ``src`` must not be sent to the session, or None when it is acceptable."""

    def bad(v: float, *, lo: float = 0.0, strict: bool = True) -> bool:
        return not math.isfinite(v) or (v <= lo if strict else v < lo)

    if isinstance(src, LaserSource):
        if bad(src.wl_um):
            return "Wavelength must be positive."
        if not math.isfinite(src.waist_s_mm):
            return "Waist position must be finite."
        if any(bad(w) for w in src.w0_mm):
            return "Waist radius w0 must be positive (x and y)."
        if any(bad(m, lo=1.0, strict=False) for m in src.m2):
            return "M² must be at least 1 (x and y)."
    elif isinstance(src, LedSource):
        if any(bad(e) for e in src.emitter_mm):
            return "Emitter size must be positive (x and y)."
        if bad(src.spectrum.center_um):
            return "Centre wavelength must be positive."
        if bad(src.spectrum.fwhm_um, strict=False) or src.spectrum.fwhm_um >= 2.0 * src.spectrum.center_um:
            return "FWHM must be non-negative and well below the centre wavelength."
        if src.pattern == "lambertian":
            if bad(src.pattern_param, strict=False):
                return "Lambertian exponent m must be non-negative."
        elif bad(src.pattern_param) or src.pattern_param >= math.pi / 2:
            return "Gaussian divergence must be in (0, π/2) rad."
        if bad(src.distance_mm):
            return "Distance to V1 must be positive and finite."
        if src.illumination == "kohler" and (src.f_condenser_mm is None or bad(src.f_condenser_mm)):
            return "Köhler illumination needs a positive condenser focal length."
    return None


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
        self._param_by_pattern = dict(_DEFAULT_PATTERN_PARAM)
        self._shown_pattern = "lambertian"
        self._accepted_preset = 0  # combo index of the last preset entry that was accepted (0 = Custom)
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
        self.error_label = QtWidgets.QLabel()
        self.error_label.setObjectName("source_error")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b3261e;")
        self.error_label.setVisible(False)
        self.distance_note = QtWidgets.QLabel()
        self.distance_note.setObjectName("source_distance_note")
        self.distance_note.setWordWrap(True)

        # laser
        self.laser_wl = _spin("laser_wl_nm", 100.0, 20000.0, _FALLBACK_WL_UM * 1000.0, " nm")
        self.laser_w0 = _spin("laser_w0_mm", 1e-6, 1e4, _FALLBACK_W0_MM, " mm")
        self.laser_w0_y = _spin("laser_w0_y_mm", 1e-6, 1e4, _FALLBACK_W0_MM, " mm")
        self.laser_w0_link = QtWidgets.QCheckBox("y = x")
        self.laser_w0_link.setObjectName("laser_w0_linked")
        self.laser_w0_link.setChecked(True)
        self.laser_d = _spin("laser_diameter_mm", 2e-6, 2e4, 2 * _FALLBACK_W0_MM, " mm")
        self.laser_d.setToolTip("1/e² beam diameter at the waist along x (= 2 w0x)")
        self.laser_waist = _spin("laser_waist_mm", -1e7, 1e7, 0.0, " mm")
        self.laser_waist.setToolTip("Waist position s (0 = SURF 1 vertex, negative = upstream)")
        self.laser_m2 = _spin("laser_m2", 1.0, 1000.0, 1.0)
        self.laser_m2_y = _spin("laser_m2_y", 1.0, 1000.0, 1.0)
        self.laser_m2_link = QtWidgets.QCheckBox("y = x")
        self.laser_m2_link.setObjectName("laser_m2_linked")
        self.laser_m2_link.setChecked(True)
        self.laser_obj = _spin("laser_object_distance_mm", 1e-3, 1e9, _FALLBACK_DISTANCE_MM, " mm")
        self.laser_obj.setToolTip(
            "Object (mask) distance from the SURF 1 vertex. Any source can set it; the ZMX value is the initial one."
        )
        self.laser_obj_inf = QtWidgets.QCheckBox("\u221e")
        self.laser_obj_inf.setObjectName("laser_object_infinity")
        self.laser_obj_inf.setToolTip("Object at infinity (a mask needs a finite distance)")
        for link in (self.laser_w0_link, self.laser_m2_link):
            link.setToolTip("While checked, y follows x; editing y directly unchecks it")
        laser_page = QtWidgets.QWidget()
        lf = QtWidgets.QFormLayout(laser_page)
        lf.addRow("Wavelength", self.laser_wl)
        lf.addRow("Waist radius w0x", self.laser_w0)
        lf.addRow("Waist radius w0y", self._with_link(self.laser_w0_y, self.laser_w0_link))
        lf.addRow("Beam diameter 2·w0x", self.laser_d)
        lf.addRow("Waist position s", self.laser_waist)
        lf.addRow("M² x", self.laser_m2)
        lf.addRow("M² y", self._with_link(self.laser_m2_y, self.laser_m2_link))
        lf.addRow("Object distance", self._with_link(self.laser_obj, self.laser_obj_inf))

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
        self.led_dist.setToolTip("Emitter to SURF 1 vertex; shared with the session object distance (last write wins)")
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
        root.addWidget(self.distance_note)
        root.addWidget(self.error_label)
        root.addWidget(self.reset_btn)
        root.addStretch(1)

        for sb in (
            self.laser_wl,
            self.laser_waist,
            self.led_x,
            self.led_y,
            self.led_center,
            self.led_fwhm,
            self.led_param,
            self.led_f,
            self.led_dist,
        ):
            sb.valueChanged.connect(self._edited)
        self.laser_w0.valueChanged.connect(self._w0_edited)
        self.laser_w0_y.valueChanged.connect(lambda _v: self._y_edited(self.laser_w0_link))
        self.laser_m2.valueChanged.connect(self._m2_edited)
        self.laser_m2_y.valueChanged.connect(lambda _v: self._y_edited(self.laser_m2_link))
        self.laser_d.valueChanged.connect(self._d_edited)
        self.laser_obj.valueChanged.connect(self._object_edited)
        self.laser_obj_inf.toggled.connect(self._object_edited)
        self.laser_w0_link.toggled.connect(lambda on: self._relink(on, self.laser_w0, self.laser_w0_y))
        self.laser_m2_link.toggled.connect(lambda on: self._relink(on, self.laser_m2, self.laser_m2_y))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.led_pattern.currentIndexChanged.connect(self._pattern_changed)
        self.led_illum.currentIndexChanged.connect(self._illum_changed)
        self.preset.currentIndexChanged.connect(self._preset_chosen)
        self.reset_btn.clicked.connect(self._reset_defaults)
        self._loading = True  # initial widget state, nothing to push yet
        try:
            self._pattern_changed()
            self._illum_changed()
        finally:
            self._loading = False
        self.reset_btn.setEnabled(False)

    @staticmethod
    def _with_link(spin: QtWidgets.QDoubleSpinBox, link: QtWidgets.QCheckBox) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(spin, 1)
        lay.addWidget(link)
        return row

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
            self._seed_from_defaults()
            self._show_session_distance()
            if isinstance(src, LaserSource | LedSource):
                self._load(src)
        finally:
            self._loading = False
        self._set_error(None)
        self._update_distance_note(src)

    def _session_distance(self) -> float | None:
        """The session object distance (D12: whoever wrote last), None without a lens."""
        s = self._session
        if s is None or s.system is None:
            return None
        try:
            return s.paraxial().object_distance_mm
        except ValueError:
            return None

    def _show_session_distance(self) -> None:
        d = self._session_distance()
        if d is None:
            return
        if math.isfinite(d) and d > 0:
            self.led_dist.setValue(d)
        self._show_object_distance(d)

    def _show_object_distance(self, d: float) -> None:
        """Echo ``d`` (mm, inf allowed) in both pages' distance widgets without pushing (one shared value, D12)."""
        infinite = not math.isfinite(d)
        if not infinite and d > 0:
            self._follow(self.laser_obj, d)
            self._follow(self.led_dist, d)
        self._set_link(self.laser_obj_inf, infinite)
        self.laser_obj.setEnabled(not infinite)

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

    def _set_w0(self, w0: float, w0_y: float | None = None) -> None:
        y = w0 if w0_y is None else w0_y
        for sb, v in ((self.laser_w0, w0), (self.laser_d, 2.0 * w0), (self.laser_w0_y, y)):
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)
        self._set_link(self.laser_w0_link, self.laser_w0.value() == self.laser_w0_y.value())

    @staticmethod
    def _set_link(box: QtWidgets.QCheckBox, on: bool) -> None:
        box.blockSignals(True)
        box.setChecked(on)
        box.blockSignals(False)

    @staticmethod
    def _follow(spin: QtWidgets.QDoubleSpinBox, v: float) -> None:
        spin.blockSignals(True)
        spin.setValue(v)
        spin.blockSignals(False)

    def _load(self, src: LaserSource | LedSource) -> None:
        """Fill the widgets from ``src``. Caller holds ``_loading``."""
        if isinstance(src, LaserSource):
            self.kind.setCurrentIndex(self.kind.findData("laser"))
            self.laser_wl.setValue(src.wl_um * 1000.0)
            self._set_w0(*src.w0_mm)
            self.laser_waist.setValue(src.waist_s_mm)
            self.laser_m2.setValue(src.m2[0])
            self.laser_m2_y.setValue(src.m2[1])
            self._set_link(self.laser_m2_link, self.laser_m2.value() == self.laser_m2_y.value())
        else:
            self.kind.setCurrentIndex(self.kind.findData("led"))
            self.led_x.setValue(src.emitter_mm[0])
            self.led_y.setValue(src.emitter_mm[1])
            self.led_center.setValue(src.spectrum.center_um * 1000.0)
            self.led_fwhm.setValue(src.spectrum.fwhm_um * 1000.0)
            self._param_by_pattern[src.pattern] = src.pattern_param
            self.led_pattern.setCurrentIndex(self.led_pattern.findData(src.pattern))
            self._shown_pattern = src.pattern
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
            return LaserSource(
                wl_um=self.laser_wl.value() / 1000.0,
                w0_mm=(self.laser_w0.value(), self.laser_w0_y.value()),
                waist_s_mm=self.laser_waist.value(),
                m2=(self.laser_m2.value(), self.laser_m2_y.value()),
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

    def _send(self, src: Source) -> bool:
        """Validate and push ``src``; an invalid or rejected source leaves the session untouched."""
        session = self._session
        if session is None:
            return False
        reason = validate_source(src)
        if reason is None:
            try:
                session.set_source(src)
            except (ValueError, TypeError) as exc:  # the engine's own rejection
                reason = str(exc) or type(exc).__name__
        self._set_error(reason)
        if reason is not None:
            return False
        if isinstance(src, LedSource):  # an LED source writes the session distance (D12): echo it on the laser page
            self._show_object_distance(src.distance_mm)
        self._update_distance_note(src)
        self.source_pushed.emit(src)
        return True

    def _push(self) -> None:
        if self._loading or self._session is None:
            return
        self._send(self.current_source())

    def _set_error(self, reason: str | None) -> None:
        self.error_label.setText(reason or "")
        self.error_label.setVisible(reason is not None)

    def _update_distance_note(self, src: Source | None) -> None:
        """Show who owns the object distance (D12 last write wins)."""
        if isinstance(src, LedSource):
            self.distance_note.setText(
                f"Object distance {src.distance_mm:g} mm, written by the LED source (last write wins)."
            )
            return
        d = self._session_distance()
        if d is None:
            self.distance_note.setText("")
            return
        txt = "infinity" if math.isinf(d) else f"{d:g} mm"
        self.distance_note.setText(f"Object distance {txt}; the laser keeps its own waist position.")

    # -- edit handlers ----------------------------------------------------
    def _edited(self) -> None:
        self._mark_custom()
        self._push()

    def _w0_edited(self, v: float) -> None:
        if self._loading:
            return
        self._follow(self.laser_d, 2.0 * v)
        if self.laser_w0_link.isChecked():
            self._follow(self.laser_w0_y, v)
        self._edited()

    def _d_edited(self, v: float) -> None:
        if self._loading:
            return
        self._follow(self.laser_w0, v / 2.0)
        if self.laser_w0_link.isChecked():
            self._follow(self.laser_w0_y, self.laser_w0.value())
        self._edited()

    def _m2_edited(self, v: float) -> None:
        if not self._loading and self.laser_m2_link.isChecked():
            self._follow(self.laser_m2_y, v)
        self._edited()

    def _y_edited(self, link: QtWidgets.QCheckBox) -> None:
        """A direct y edit unlinks y from x so the two axes stay independent."""
        if not self._loading:
            self._set_link(link, False)
        self._edited()

    def _relink(self, on: bool, x: QtWidgets.QDoubleSpinBox, y: QtWidgets.QDoubleSpinBox) -> None:
        if on and not self._loading:
            self._follow(y, x.value())
            self._edited()

    def _object_edited(self, *_args: object) -> None:
        """Object (mask) distance for any source: ``set_object_distance`` (D12: a laser keeps its position)."""
        session = self._session
        if self._loading or session is None:
            return
        infinite = self.laser_obj_inf.isChecked()
        self.laser_obj.setEnabled(not infinite)
        self._write_object_distance(math.inf if infinite else self.laser_obj.value())

    def _write_object_distance(self, d: float) -> bool:
        session = self._session
        if session is None:
            return False
        try:
            session.set_object_distance(d)
        except (ValueError, TypeError) as exc:
            self._set_error(str(exc) or type(exc).__name__)
            return False
        self._set_error(None)
        src = session.source
        self._show_object_distance(d)
        self._update_distance_note(src)
        if src is not None:
            self.source_pushed.emit(src)  # lets the window refresh dependants (paraxial summary, mask plane)
        return True

    def _mark_custom(self) -> None:
        if self.preset.currentIndex() != 0 and not self._loading:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)
            self.preset.setToolTip("")
            self._accepted_preset = 0

    def _kind_changed(self) -> None:
        self.stack.setCurrentIndex(0 if self.kind.currentData() == "laser" else 1)
        if self.kind.currentData() == "led" and not self._loading:
            d = self._session_distance()  # a page switch must not write a stale distance
            if d is not None and math.isfinite(d) and d > 0:
                self._follow(self.led_dist, d)
        self._edited()

    def _pattern_changed(self) -> None:
        pattern = self.led_pattern.currentData()
        if pattern != self._shown_pattern:  # each pattern keeps its own parameter (m and θ differ in scale)
            self._param_by_pattern[self._shown_pattern] = self.led_param.value()
            self._shown_pattern = pattern
            self.led_param.blockSignals(True)
            self.led_param.setValue(self._param_by_pattern[pattern])
            self.led_param.blockSignals(False)
        self.led_param_label.setText("Exponent m" if pattern == "lambertian" else "Divergence θ (rad)")
        self._edited()

    def _illum_changed(self) -> None:
        self.led_f.setEnabled(self.led_illum.currentData() == "kohler")
        self._edited()

    def _revert_preset_combo(self) -> None:
        """Show the last accepted entry again after a refusal (signals blocked)."""
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(self._accepted_preset)
        self.preset.blockSignals(False)
        idx = self.preset.currentData()
        self.preset.setToolTip(self._presets[idx].provenance if idx not in (None, "") else "")

    def _preset_chosen(self) -> None:
        idx = self.preset.currentData()
        if idx in (None, "") or self._session is None:
            self.preset.setToolTip("")
            self._accepted_preset = self.preset.currentIndex()
            return
        preset = self._presets[idx]
        src = preset.source
        if not isinstance(src, LaserSource | LedSource):
            self._set_error(f"Preset {preset.name!r} is not a laser or LED source.")
            self._revert_preset_combo()
            return
        reason = validate_source(src)
        if reason is not None:
            self._set_error(f"Preset {preset.name!r}: {reason}")
            self._revert_preset_combo()
            return
        self.preset.setToolTip(preset.provenance)
        self._loading = True
        try:
            self._load(src)
        finally:
            self._loading = False
        if self._send(src):
            self._accepted_preset = self.preset.currentIndex()
        else:
            self._revert_preset_combo()

    def _reset_defaults(self) -> None:
        d = self._defaults
        if d is None or self._session is None:
            return
        self._loading = True
        try:
            self.kind.setCurrentIndex(self.kind.findData("laser"))
            self.stack.setCurrentIndex(0)
            self._seed_from_defaults()
            self._set_w0(self.laser_w0.value())
            self.laser_waist.setValue(0.0)
            self.laser_m2.setValue(1.0)
            self.laser_m2_y.setValue(1.0)
            self._set_link(self.laser_m2_link, True)
            self.preset.setCurrentIndex(0)
            self._show_object_distance(d.object_distance_mm)
        finally:
            self._loading = False
        self._push()  # source first: an LED must never be installed at an infinite distance
        current = self._session_distance()
        if current is None or current != d.object_distance_mm:  # a distance the LED page wrote stays otherwise
            self._write_object_distance(d.object_distance_mm)
