"""AC-17: mask image I/O (plan l.803, ac_constants [ac17]).

8-bit, 16-bit and RGB PNGs written into the Korean-path temp dir are loaded with
``ENTRYPOINTS["load_mask"]`` (``LoadMaskFn``). Checks: shape preserved, t in [0, 1],
t = sqrt(I/I_max) within ``tol_amplitude``, dx = dy = width/nx, RGB -> luminance.
"""
from __future__ import annotations

import importlib
import tomllib
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS

_AC17 = tomllib.loads((Path(__file__).parents[1] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))["ac17"]
TOL = _AC17["tol_amplitude"]  # [ac17].tol_amplitude
T_MIN, T_MAX = _AC17["t_range"]  # [ac17].t_range
MASK_FILE = _AC17["mask_file"]  # [ac17].mask_file (non-ASCII file name)

NY, NX = 24, 40  # non-square on purpose: shape and dx = width/nx must not mix up axes
WIDTH_MM = 2.0

pytestmark = [pytest.mark.ac("AC-17")]


def _resolve(name: str):
    module, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(module), attr)


def _gray_ramp(max_value: int) -> np.ndarray:
    """Asymmetric ramp (distinguishes flips/transposes); minimum 0, maximum ``max_value``."""
    rows = np.linspace(0.0, 1.0, NY)[:, None]
    cols = np.linspace(0.0, 1.0, NX)[None, :]
    ramp = (0.5 * rows + 0.5 * cols) ** 1.5
    return np.rint(ramp / ramp.max() * max_value).astype(np.int64)


def _save(path: Path, array: np.ndarray, kind: str) -> None:
    from PIL import Image

    if kind == "8bit":
        Image.fromarray(array.astype(np.uint8)).save(path)
    elif kind == "16bit":
        Image.fromarray(array.astype("<u2")).save(path)
    else:
        Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def _load(path: Path, width_mm: float = WIDTH_MM):
    return _resolve("load_mask")(path, width_mm)


def _t(mask) -> np.ndarray:
    t = np.asarray(mask.t)
    assert np.all(np.imag(t) == 0.0)  # amplitude transmission is real for image files
    return np.real(t).astype(np.float64)


@pytest.mark.parametrize("kind,max_value", [("8bit", 200), ("16bit", 50000)])
def test_gray_t_equals_sqrt_of_intensity_ratio(kor_tmp_path, kind, max_value):
    # t = sqrt(I/I_max), I_max = brightest pixel of the file (not the format's full scale)
    intensity = _gray_ramp(max_value)
    path = kor_tmp_path / MASK_FILE
    _save(path, intensity, kind)
    t = _t(_load(path))
    expected = np.sqrt(intensity / intensity.max())
    assert np.max(np.abs(t - expected)) <= TOL  # [ac17].tol_amplitude


@pytest.mark.parametrize("kind,max_value", [("8bit", 255), ("16bit", 65535)])
def test_gray_full_scale_pixels_map_to_one_and_zero_to_zero(kor_tmp_path, kind, max_value):
    intensity = _gray_ramp(max_value)
    path = kor_tmp_path / f"full_{kind}.png"
    _save(path, intensity, kind)
    t = _t(_load(path))
    assert t.max() == pytest.approx(1.0, abs=TOL)
    assert t.min() == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize("kind,max_value", [("8bit", 255), ("16bit", 65535), ("RGB", 255)])
def test_t_stays_within_unit_range(kor_tmp_path, kind, max_value):
    intensity = _gray_ramp(max_value)
    array = np.stack([intensity] * 3, axis=-1) if kind == "RGB" else intensity
    path = kor_tmp_path / f"range_{kind}.png"
    _save(path, array, kind)
    t = _t(_load(path))
    assert t.min() >= T_MIN
    assert t.max() <= T_MAX


@pytest.mark.parametrize("kind", ["8bit", "16bit", "RGB"])
def test_shape_is_preserved(kor_tmp_path, kind):
    intensity = _gray_ramp(255 if kind != "16bit" else 65535)
    array = np.stack([intensity] * 3, axis=-1) if kind == "RGB" else intensity
    path = kor_tmp_path / f"shape_{kind}.png"
    _save(path, array, kind)
    assert _t(_load(path)).shape == (NY, NX)  # (ny, nx), file row order


@pytest.mark.parametrize("kind", ["8bit", "16bit", "RGB"])
def test_pixel_pitch_is_width_over_nx_on_both_axes(kor_tmp_path, kind):
    intensity = _gray_ramp(255 if kind != "16bit" else 65535)
    array = np.stack([intensity] * 3, axis=-1) if kind == "RGB" else intensity
    path = kor_tmp_path / f"pitch_{kind}.png"
    _save(path, array, kind)
    mask = _load(path, 2.0)
    assert mask.dx_mm == pytest.approx(2.0 / NX, rel=1e-12)
    assert mask.dy_mm == pytest.approx(2.0 / NX, rel=1e-12)  # square pixels: dy = dx


def test_physical_height_follows_aspect_ratio(kor_tmp_path):
    path = kor_tmp_path / "aspect.png"
    _save(path, _gray_ramp(255), "8bit")
    mask = _load(path, 3.0)
    assert mask.t.shape[1] * mask.dx_mm == pytest.approx(3.0, rel=1e-12)
    assert mask.t.shape[0] * mask.dy_mm == pytest.approx(3.0 * NY / NX, rel=1e-12)


def test_pixel_pitch_scales_linearly_with_requested_width(kor_tmp_path):
    path = kor_tmp_path / "scale.png"
    _save(path, _gray_ramp(255), "8bit")
    assert _load(path, 4.0).dx_mm == pytest.approx(2.0 * _load(path, 2.0).dx_mm, rel=1e-12)


def test_rgb_gray_pixels_match_equivalent_8bit_gray_file(kor_tmp_path):
    # R = G = B must reduce to the plain grayscale result for any luminance weighting
    intensity = _gray_ramp(220)
    gray_path = kor_tmp_path / "g.png"
    rgb_path = kor_tmp_path / "rgb.png"
    _save(gray_path, intensity, "8bit")
    _save(rgb_path, np.stack([intensity] * 3, axis=-1), "RGB")
    assert np.max(np.abs(_t(_load(rgb_path)) - _t(_load(gray_path)))) <= TOL


def test_rgb_white_pixel_has_unit_transmission(kor_tmp_path):
    rgb = np.zeros((NY, NX, 3), dtype=np.uint8)
    rgb[3, 5] = (255, 255, 255)
    path = kor_tmp_path / "white.png"
    _save(path, rgb, "RGB")
    t = _t(_load(path))
    assert t[3, 5] == pytest.approx(1.0, abs=TOL)
    assert t.sum() == pytest.approx(1.0, abs=TOL)


def test_rgb_primary_luminances_sum_to_white(kor_tmp_path):
    # Luminance is a convex combination of channels: I_R + I_G + I_B = I_white for pure
    # primaries at full scale, whatever the exact weights (with I_max = I_white).
    rgb = np.zeros((NY, NX, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb[0, 1] = (0, 255, 0)
    rgb[0, 2] = (0, 0, 255)
    rgb[0, 3] = (255, 255, 255)
    path = kor_tmp_path / "primaries.png"
    _save(path, rgb, "RGB")
    t = _t(_load(path))
    assert t[0, 0] ** 2 + t[0, 1] ** 2 + t[0, 2] ** 2 == pytest.approx(t[0, 3] ** 2, abs=TOL)


def test_rgb_primaries_use_rec709_luma_weights(kor_tmp_path):
    # I = 0.2126 R + 0.7152 G + 0.0722 B on stored values; t = sqrt(I / I_max), with white = I_max
    w_r, w_g, w_b = _AC17["luma_weights"]  # [ac17].luma_weights (Rec.709)
    rgb = np.zeros((NY, NX, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb[0, 1] = (0, 255, 0)
    rgb[0, 2] = (0, 0, 255)
    rgb[0, 3] = (255, 255, 255)
    path = kor_tmp_path / "order.png"
    _save(path, rgb, "RGB")
    t = _t(_load(path))
    assert t[0, 3] == pytest.approx(1.0, abs=TOL)
    # t^2 error is about 2 t dt <= 2 TOL
    for col, weight in enumerate((w_r, w_g, w_b)):
        assert t[0, col] ** 2 == pytest.approx(weight, abs=2 * TOL)


@pytest.mark.gui
@pytest.mark.wip
def test_mask_tab_is_a_session_panel_with_injected_loader():
    # The factory binds the loader with functools.partial (SessionPanel docstring).
    from PySide6.QtWidgets import QApplication

    from optray.contracts.engine_api import SessionPanel
    from optray.engine.mock import MockSession

    app = QApplication.instance() or QApplication([])
    assert app is not None
    factory = partial(_resolve("gui.mask_tab"), load_mask=_resolve("load_mask"))
    panel = factory(parent=None)
    assert isinstance(panel, SessionPanel)
    panel.set_session(MockSession())


@pytest.mark.gui
@pytest.mark.wip
def test_mask_tab_open_button_loads_the_chosen_file_and_previews_it(kor_tmp_path, monkeypatch):
    # GUI file-open path: click "열기..." with the file dialog bypassed (path injected), using the
    # Korean file name; the injected loader must receive that path and the preview must hold data.
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

    app = QApplication.instance() or QApplication([])
    path = kor_tmp_path / MASK_FILE
    _save(path, _gray_ramp(255), "8bit")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))

    real_load = _resolve("load_mask")
    seen: list[Path] = []

    def spy_load(p, width_mm):
        seen.append(Path(p))
        return real_load(p, width_mm)

    panel = partial(_resolve("gui.mask_tab"), load_mask=spy_load)(parent=None)
    (open_btn,) = [b for b in panel.findChildren(QPushButton) if b.text().startswith("열기")]
    open_btn.click()
    app.processEvents()
    assert seen == [path]
    assert panel.mask is not None
    assert panel.mask.t.shape == (NY, NX)
    shapes = [w.image_shape() for w in panel.findChildren(pg.PlotWidget) if hasattr(w, "image_shape")]
    assert (NY, NX) in shapes  # the mask preview ImageItem holds the loaded image
