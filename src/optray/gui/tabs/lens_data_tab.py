"""Lens data tab (plan M7, §2(e) e1 display), contract v1.

Shows the ``LensDataView`` of a session: the surface table, the paraxial summary (cardinal points
per axis) and the element matrices in the Mondal ``[y, θ]`` form (e1, det = n_in/n_out) next to
the determinant, so the reduced (e2, det = 1) internals can be cross-checked against the book.

Glass cells carry a text match badge (exact / alias / proxy / model / missing, or ``range`` when the
index is not defined at the active λ); a load rejection (``LoadResult`` with ``ok = False``) is shown
with its reason code and message while the previously loaded lens stays in the tables.
``refresh()`` is idempotent: it rebuilds only when the session's system or generation changed.
"""

from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import LensDataRow, LensDataView, ParaxialSummary, SessionProtocol
from optray.contracts.zmx_types import LoadResult

SURFACE_HEADERS = ("#", "Type", "R (mm)", "Thickness (mm)", "Glass", "Match", "n", "Semi-dia (mm)", "Conic", "Stop")
CARDINAL_HEADERS = ("Axis", "EFL", "BFL", "FFL", "H (s)", "H′ (s)")
MATRIX_HEADERS = ("Element", "A", "B", "C", "D", "det")

# Match types that need the user's attention (D4): shown with a text badge, not colour alone.
_MATCH_BADGE = {"exact": "exact", "alias": "alias", "proxy": "proxy !", "model": "model !", "missing": "missing !!"}
_MATCH_WARN = {"proxy", "model", "missing"}
_MATCH_TIP = {
    "proxy": "Proxy glass: a nearby catalog material stands in for this name (see the warnings)",
    "model": "Model glass built from the nd/vd on the GLAS line; not a catalog dispersion",
    "missing": "Glass could not be resolved; paraxial data is unavailable",
}
_RANGE_BADGE = "range !"
_RANGE_TIP = "Index is not defined at the active wavelength (never extrapolated); paraxial data is unavailable"


def match_badge(row: LensDataRow) -> tuple[str, str | None, bool]:
    """(badge text, tooltip, needs attention) of a surface row's glass match (D4, AC-4)."""
    mt = row.match_type
    if mt is None:
        return "—", None, False
    if mt != "missing" and row.glass is not None and row.n_primary is None:
        return _RANGE_BADGE, _RANGE_TIP, True
    return _MATCH_BADGE.get(mt, mt), _MATCH_TIP.get(mt), mt in _MATCH_WARN


def fmt(value: float | None, digits: int = 6) -> str:
    """Compact number text; ``∞`` for flat radii / infinite distances, ``—`` for None."""
    if value is None:
        return "—"
    if math.isinf(value):
        return "∞" if value > 0 else "−∞"
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}g}"


def _mono() -> QtGui.QFont:
    return QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)


def _item(text: str, numeric: bool = False, tip: str | None = None) -> QtWidgets.QTableWidgetItem:
    it = QtWidgets.QTableWidgetItem(text)
    it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
    if numeric:
        it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
    if tip:
        it.setToolTip(tip)
    return it


def _table(headers: tuple[str, ...], name: str) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setObjectName(name)
    t.setHorizontalHeaderLabels(list(headers))
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.setFont(_mono())
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def _det2(m: object) -> float:
    return float(m[0][0] * m[1][1] - m[0][1] * m[1][0])  # type: ignore[index]


class LensDataTab(QtWidgets.QWidget):
    """Read-only lens data view. Implements ``SessionPanel``; no z cursor."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._view: LensDataView | None = None
        self._key: tuple[object, object] | None = None  # (system, generation) the tables were filled for

        self._status = QtWidgets.QLabel("No lens loaded")
        self._status.setObjectName("status")
        self._warnings = QtWidgets.QLabel()
        self._warnings.setObjectName("warnings")
        self._warnings.setWordWrap(True)
        self._warnings.setVisible(False)
        self._rejection = QtWidgets.QLabel()
        self._rejection.setObjectName("rejection")
        self._rejection.setWordWrap(True)
        self._rejection.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._rejection.setVisible(False)
        self._summary = QtWidgets.QLabel()
        self._summary.setObjectName("summary")
        self._summary.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)

        self.surfaces = _table(SURFACE_HEADERS, "surfaces")
        self.cardinals = _table(CARDINAL_HEADERS, "cardinals")
        self.matrices = _table(MATRIX_HEADERS, "matrices")
        self.matrices.setToolTip("Mondal [y, θ] form (e1): refraction [[1, 0], [−Δn/(n′R), n/n′]], det = n/n′")

        self._cardinal_box = self._group("Paraxial summary", self._summary, self.cardinals)
        self._matrix_box = self._group("Element matrices — Mondal [y, θ] form (e1)", self.matrices)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self._status)
        lay.addWidget(self._rejection)
        lay.addWidget(self._warnings)
        lay.addWidget(self.surfaces, 3)
        lay.addWidget(self._cardinal_box, 1)
        lay.addWidget(self._matrix_box, 2)
        self._set_empty()

    @staticmethod
    def _group(title: str, *widgets: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox(title)
        lay = QtWidgets.QVBoxLayout(box)
        for w in widgets:
            lay.addWidget(w)
        return box

    # -- SessionPanel ------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session and refill from ``session.lens_data()``."""
        self._session = session
        self._rejection.setVisible(False)
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        """Refill from the session. Cheap and idempotent: a no-op while the session's system and
        generation are the ones already shown (``LensDataView`` has no generation of its own)."""
        session = self._session
        if session is None:
            return
        system = session.system
        if system is None:
            self._key = None
            self._set_empty()
            return
        key = (system, getattr(session, "generation", None))
        if not force and self._view is not None and self._key is not None:
            if self._key[0] is key[0] and key[1] is not None and self._key[1] == key[1]:
                return
        self.set_view(session.lens_data())
        self._key = key

    def show_load_result(self, result: LoadResult) -> None:
        """Slot for ``LensBrowser.lens_opened`` / the main window: show the reason of a rejected
        load (the session keeps the previous lens, so the tables are left alone), or clear it and
        refresh after a successful one."""
        if result.ok:
            self._rejection.setVisible(False)
            self.refresh()
            return
        code = result.reason.value if result.reason is not None else "unknown"
        self._rejection.setText(f"⛔ Load rejected [{code}]: {result.message}")
        self._rejection.setVisible(True)

    @property
    def view(self) -> LensDataView | None:
        return self._view

    # -- filling -----------------------------------------------------------
    def _set_empty(self) -> None:
        self._view = None
        for t in (self.surfaces, self.cardinals, self.matrices):
            t.setRowCount(0)
        self._summary.setText("")
        self._warnings.setVisible(False)
        self._status.setText("No lens loaded")

    def set_view(self, view: LensDataView) -> None:
        self._view = view
        self._key = None  # a directly set view is not tied to a session state
        self._status.setText(f"{len(view.rows)} surfaces")
        self._fill_surfaces(view.rows)
        self._fill_paraxial(view.paraxial)
        self._fill_matrices(view)
        self._warnings.setVisible(bool(view.warnings))
        self._warnings.setText("\n".join(f"⚠ {w}" for w in view.warnings))

    def _fill_surfaces(self, rows: tuple[LensDataRow, ...]) -> None:
        t = self.surfaces
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            match, tip, attention = match_badge(r)
            cells = (
                (str(r.index), True),
                (r.kind, False),
                (fmt(r.radius_mm), True),
                (fmt(r.thickness_mm), True),
                (r.glass or "—", False),
                (match, False),
                (fmt(r.n_primary, 8), True),
                (fmt(r.semi_diameter_mm), True),
                (fmt(r.conic), True),
                ("STOP" if r.is_stop else "", False),
            )
            for j, (text, num) in enumerate(cells):
                t.setItem(i, j, _item(text, num))
            it = t.item(i, 5)
            assert it is not None
            if tip:
                it.setToolTip(tip)
            if attention:
                f = it.font()
                f.setBold(True)
                it.setFont(f)

    def _fill_paraxial(self, p: ParaxialSummary) -> None:
        y = p.cardinal_y
        self._summary.setText(
            f"λ = {fmt(p.wl_um)} µm    EFL = {fmt(y.efl_mm)}    BFL = {fmt(y.bfl_mm)}    "
            f"H = {fmt(y.h_s_mm)}    H′ = {fmt(y.hp_s_mm)}  (y axis, s from SURF 1 vertex, mm)\n"
            f"object = {fmt(p.object_distance_mm)} mm (from SURF 1 vertex)\n"
            f"image s = {fmt(p.image_s_mm)} mm    magnification = {fmt(p.magnification)}"
        )
        t = self.cardinals
        t.setRowCount(2)
        for i, (name, c) in enumerate((("x", p.cardinal_x), ("y", p.cardinal_y))):
            vals = (name, fmt(c.efl_mm), fmt(c.bfl_mm), fmt(c.ffl_mm), fmt(c.h_s_mm), fmt(c.hp_s_mm))
            for j, text in enumerate(vals):
                t.setItem(i, j, _item(text, numeric=j > 0))

    def _fill_matrices(self, view: LensDataView) -> None:
        t = self.matrices
        t.setRowCount(len(view.element_matrices_e1))
        for i, (label, m) in enumerate(view.element_matrices_e1):
            vals = (label, fmt(m[0][0]), fmt(m[0][1]), fmt(m[1][0]), fmt(m[1][1]), fmt(_det2(m)))
            for j, text in enumerate(vals):
                t.setItem(i, j, _item(text, numeric=j > 0))
