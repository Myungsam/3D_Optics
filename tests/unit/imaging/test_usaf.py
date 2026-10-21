import numpy as np
import pytest

from optray.imaging.usaf import ELEMENTS_PER_GROUP, usaf_frequency, usaf_layout, usaf_mask


def test_frequency_formula_standard_values():
    assert usaf_frequency(0, 1) == pytest.approx(1.0)
    assert usaf_frequency(2, 1) == pytest.approx(4.0)
    assert usaf_frequency(2, 3) == pytest.approx(5.04, abs=0.005)
    assert usaf_frequency(3, 6) == pytest.approx(14.25, abs=0.005)
    assert usaf_frequency(-2, 1) == pytest.approx(0.25)
    for g in range(-2, 8):  # one octave per group
        assert usaf_frequency(g, 1) * 2 == pytest.approx(usaf_frequency(g + 1, 1))
        assert usaf_frequency(g, 6) * 2 ** (1 / 6) == pytest.approx(usaf_frequency(g + 1, 1))


@pytest.mark.parametrize("bad", [0, 7])
def test_bad_element(bad):
    with pytest.raises(ValueError):
        usaf_frequency(0, bad)


def test_layout_counts_and_bar_width():
    els, w, h = usaf_layout([2, 3])
    assert len(els) == 2 * ELEMENTS_PER_GROUP
    assert w > 0 and h > 0
    for el in els:
        assert el.bar_mm == pytest.approx(1 / (2 * el.f_lp_mm))
        x0, x1, y0, y1 = el.vertical
        assert x1 - x0 == pytest.approx(5 * el.bar_mm)
        assert y1 - y0 == pytest.approx(5 * el.bar_mm)
        assert x1 <= w and y1 <= h


def test_layout_elements_do_not_overlap():
    els, _, _ = usaf_layout([1, 2])
    boxes = [b for el in els for b in (el.vertical, el.horizontal)]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]


def test_mask_period_matches_frequency():
    dx = 0.005  # 5 um
    m = usaf_mask([2], dx)
    els, _, _ = usaf_layout([2], 2 * dx)
    el = next(e for e in els if e.element == 1)  # 4 lp/mm -> period 0.25 mm = 50 px
    x0, x1, y0, y1 = el.vertical
    row = m.t[int(((y0 + y1) / 2) / dx), int(x0 / dx) - 1 : int(x1 / dx) + 1]
    edges = np.flatnonzero(np.diff((row < 0.5).astype(int)) == 1)
    assert len(edges) == 3  # three dark bars
    assert np.diff(edges).mean() * dx == pytest.approx(1 / el.f_lp_mm, abs=dx)


def test_polarity_and_values():
    d = 0.005
    pos = usaf_mask([2], d)
    neg = usaf_mask([2], d, bars_transmit=True)
    assert set(np.unique(pos.t)) == {0.0, 1.0}
    assert np.array_equal(pos.t, 1.0 - neg.t)
    assert pos.dx_mm == pos.dy_mm == d and not pos.periodic
    assert pos.t.dtype == np.float64


def test_horizontal_and_vertical_triplets_are_orthogonal():
    d = 0.005
    m = usaf_mask([2], d)
    els, _, _ = usaf_layout([2], 2 * d)
    el = next(e for e in els if e.element == 1)
    for box, axis in ((el.vertical, 0), (el.horizontal, 1)):
        x0, x1, y0, y1 = box
        sub = m.t[int(y0 / d) + 1 : int(y1 / d) - 1, int(x0 / d) + 1 : int(x1 / d) - 1]
        along = sub.std(axis=axis).max()  # no variation along bar length
        assert along == 0.0
        assert sub.min() == 0.0 and sub.max() == 1.0


def test_unresolvable_elements_skipped_and_all_unresolvable_raises():
    m = usaf_mask([0, 5], 0.05)  # group 5 (32+ lp/mm) cannot be sampled at 50 um
    els, w, h = usaf_layout([0, 5], 0.1)
    x5 = min(e.vertical[0] for e in els if e.group == 5)
    assert m.t[:, int(x5 / 0.05) :].min() == 1.0  # nothing drawn there
    with pytest.raises(ValueError):
        usaf_mask([5], 0.05)


def test_invalid_args():
    with pytest.raises(ValueError):
        usaf_mask([2], 0.0)
    with pytest.raises(ValueError):
        usaf_layout([])


def test_layout_canvas_has_no_trailing_gap():
    els, w, h = usaf_layout([2, 3], margin_mm=0.0)
    assert h == pytest.approx(max(el.vertical[3] for el in els))
    assert w == pytest.approx(max(el.horizontal[1] for el in els))
    els, w, h = usaf_layout([2], margin_mm=0.1)
    assert h == pytest.approx(max(el.vertical[3] for el in els) + 0.1)
