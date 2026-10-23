"""Unit tests for imaging/mask.load_mask (edge cases beyond AC-17)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from optray.imaging.mask import load_mask


def test_rgba_alpha_is_ignored_and_name_is_stem(kor_tmp_path):
    rgba = np.zeros((4, 6, 4), dtype=np.uint8)
    rgba[1, 2] = (255, 255, 255, 3)
    rgba[2, 3] = (0, 0, 0, 255)
    path = kor_tmp_path / "알파.png"
    Image.fromarray(rgba, mode="RGBA").save(path)
    mask = load_mask(path, 3.0)
    assert mask.t[1, 2] == pytest.approx(1.0, abs=1e-12)
    assert mask.t[2, 3] == 0.0
    assert mask.name == "알파"
    assert mask.dx_mm == mask.dy_mm == pytest.approx(0.5)
    assert not mask.periodic


def test_palette_and_bilevel_files_load(kor_tmp_path):
    bits = np.zeros((5, 8), dtype=bool)
    bits[2, 4] = True
    p1 = kor_tmp_path / "bilevel.png"
    Image.fromarray(bits).save(p1)
    t = load_mask(p1, 1.0).t
    assert t.shape == (5, 8)
    assert t[2, 4] == 1.0 and t.sum() == 1.0


def test_all_black_image_is_rejected(kor_tmp_path):
    path = kor_tmp_path / "black.png"
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="black"):
        load_mask(path, 1.0)


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan")])
def test_nonpositive_width_is_rejected(kor_tmp_path, width):
    path = kor_tmp_path / "w.png"
    Image.fromarray(np.full((4, 4), 9, dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="width_mm"):
        load_mask(path, width)


def test_missing_file_raises(kor_tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mask(kor_tmp_path / "없음.png", 1.0)


def test_row_order_and_axes_follow_file(kor_tmp_path):
    arr = np.zeros((3, 5), dtype=np.uint8)
    arr[0, 4] = 255
    path = kor_tmp_path / "corner.png"
    Image.fromarray(arr).save(path)
    t = load_mask(path, 5.0).t
    assert np.argwhere(t == 1.0).tolist() == [[0, 4]]
